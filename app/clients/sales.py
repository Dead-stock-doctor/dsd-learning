"""A day's sales from the event stream `sale.completed`: learning needs them to tell apart what /replay adds together."""
import logging
from typing import NamedTuple

import redis.asyncio as aioredis
from redis.exceptions import RedisError

from dsd_contracts import SaleCompleted, from_stream, parse_day_key, payload_of, stream_name

from ..settings import settings

log = logging.getLogger(__name__)


class SoldUnits(NamedTuple):
    hour: int  # hour of the day
    units: int
    price: float
    channel: str


def parse_key(key: str) -> tuple[int, int]:
    """(day, hour) from inventory's key: 'day-3:<batch>:shelf:10' ends in the hour of the day, and other channels,
    'day-3:<batch>:offer:<proposal>:58', in the hour since day 1."""
    return parse_day_key(key)  # the contract's format (D51); ValueError for any other key


async def of_day(sim_day: int) -> dict[str, list[SoldUnits]] | None:
    """{batch_id: its sales that day, in order}. None when the stream cannot be read. The caller checks each batch's
    total against its outcome, so a missing event means no lesson, not a wrong one."""
    if not settings.bus_enabled:
        return None
    r = aioredis.from_url(settings.redis_url)
    try:
        entries = await r.xrange(stream_name("sale.completed"))
    except (RedisError, OSError) as e:
        log.warning(f"sales of day {sim_day} not read: {e!r}")
        return None
    finally:
        await r.aclose()
    out: dict[str, list[SoldUnits]] = {}
    seen = set()
    for _, fields in entries:
        try:
            ev = from_stream(fields)
            day, hour = parse_key(ev.idempotency_key)
            p = payload_of(ev)
        except ValueError:
            continue
        if day == sim_day and isinstance(p, SaleCompleted) and ev.event_id not in seen:
            seen.add(ev.event_id)
            out.setdefault(p.batch_id, []).append(SoldUnits(hour, p.units, p.price, p.channel))
    return {b: sorted(s, key=lambda x: x.hour) for b, s in out.items()}
