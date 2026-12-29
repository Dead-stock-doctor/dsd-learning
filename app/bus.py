"""Minimal Redis Streams consumer.  # TODO: replace with dsd_common

Streams `dsd.<type>` (events.stream_name), entries with one field `event` (events.from_stream), consumer group
per service, seen event_ids in the Redis set `seen:<group>`.
"""
import asyncio
import logging
import socket
from collections.abc import Awaitable, Callable

import redis.asyncio as aioredis
from redis.exceptions import ResponseError

from dsd_common.metrics import EVENTS_CONSUMED
from dsd_contracts import Event, EventType, from_stream, stream_name

log = logging.getLogger(__name__)
Handler = Callable[[Event], Awaitable[object]]


class Consumer:
    def __init__(self, url: str, group: str, types: list[EventType], handler: Handler):
        self.url, self.group, self.handler = url, group, handler
        self.streams = [stream_name(t) for t in types]  # within one read, handled in this order
        self.name = f"{group}-{socket.gethostname()}"
        self._task: asyncio.Task | None = None

    async def _ensure_groups(self, r) -> None:
        for s in self.streams:
            try:
                await r.xgroup_create(s, self.group, id="0", mkstream=True)
            except ResponseError as e:
                if "BUSYGROUP" not in str(e):
                    raise

    async def _handle(self, r, stream: str, msg_id, fields) -> None:
        try:
            ev = from_stream(fields)
        except Exception:
            log.exception(f"unreadable entry {stream} {msg_id}; acked and skipped")
            await r.xack(stream, self.group, msg_id)
            return
        seen = f"seen:{self.group}"
        if not await r.sismember(seen, str(ev.event_id)):
            await self.handler(ev)  # raises -> not acked, retried from the pending list
            await r.sadd(seen, str(ev.event_id))
            EVENTS_CONSUMED.labels(type=ev.type).inc()
        await r.xack(stream, self.group, msg_id)

    async def _loop(self) -> None:
        while True:
            try:
                r = aioredis.from_url(self.url)
                await self._ensure_groups(r)
                log.info(f"consumer {self.name} on {self.streams}")
                start = "0"  # drain our pending entries first, then new ones
                while True:
                    resp = await r.xreadgroup(self.group, self.name, dict.fromkeys(self.streams, start),
                                              count=100, block=2000)
                    got = {(k.decode() if isinstance(k, bytes) else k): v for k, v in (resp or [])}
                    if start == "0" and not any(got.values()):
                        start = ">"
                        continue
                    for s in self.streams:
                        for msg_id, fields in got.get(s, []):
                            await self._handle(r, s, msg_id, fields)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("bus consumer error; retrying in 5 s")
                await asyncio.sleep(5)

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
