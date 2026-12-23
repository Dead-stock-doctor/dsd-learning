import asyncio
import os

import pytest

from app.bus import Consumer
from dsd_contracts import DayClosed, make_event, stream_name, to_stream

pytestmark = pytest.mark.integration
URL = os.environ.get("REDIS_URL", "")
STREAMS = [stream_name("outcome.recorded"), stream_name("day.closed")]


@pytest.fixture
async def r():
    import redis.asyncio as aioredis
    if not URL:
        pytest.skip("REDIS_URL not set")
    c = aioredis.from_url(URL)
    try:
        await c.ping()
    except Exception:
        pytest.skip("redis not reachable")
    await c.delete(*STREAMS, "seen:test-learning")
    yield c
    await c.delete(*STREAMS, "seen:test-learning")
    await c.aclose()


async def test_consumer_reads_from_stream_and_skips_seen(r):
    seen = []

    async def handler(e):
        seen.append(e.event_id)

    ev = make_event("day.closed", DayClosed(store_id="s", sim_day=1), "k")
    await r.xadd(stream_name("day.closed"), to_stream(ev))
    await r.xadd(stream_name("day.closed"), to_stream(ev))  # same event_id twice -> handled once
    c = Consumer(URL, "test-learning", ["outcome.recorded", "day.closed"], handler)
    c.start()
    for _ in range(50):
        if seen:
            break
        await asyncio.sleep(0.1)
    await asyncio.sleep(0.5)
    await c.stop()
    assert seen == [ev.event_id]
    assert (await r.xpending(stream_name("day.closed"), "test-learning"))["pending"] == 0
