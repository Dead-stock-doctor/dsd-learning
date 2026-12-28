import asyncio
import os

import pytest

from app.bus import Consumer
from dsd_contracts import DayClosed, SaleCompleted, make_event, stream_name, to_stream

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


async def test_a_days_sales_come_from_the_stream_once_each(r, monkeypatch):
    from app.clients import sales
    from app.settings import settings
    monkeypatch.setattr(settings, "bus_enabled", True)
    monkeypatch.setattr(settings, "redis_url", URL)
    stream = stream_name("sale.completed")
    await r.delete(stream)
    try:
        def sale(key, units, channel="shelf"):
            return make_event("sale.completed", SaleCompleted(batch_id="B", units=units, price=60.0, channel=channel), key)
        first = sale("day-2:B:shelf:10", 3)
        for ev in (sale("day-2:B:offer:p-1:45", 2, "offer"), first, first, sale("day-1:B:shelf:10", 9)):
            await r.xadd(stream, to_stream(ev))
        assert await sales.of_day(2) == {"B": [(10, 3, 60.0, "shelf"), (21, 2, 60.0, "offer")]}
        monkeypatch.setattr(settings, "redis_url", "redis://127.0.0.1:1/0")
        assert await sales.of_day(2) is None  # Redis down: unknown, not "nothing sold"
    finally:
        await r.delete(stream)
