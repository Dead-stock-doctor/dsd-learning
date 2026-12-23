"""Fake day (dev only): stands in for A's scripts/run_day.py and B's orchestrator.

For each batch: build the AgentTask as B will (lessons via /lessons/search with sim.situation_text, posteriors
via repeated keys, floor = max(unit_cost, batch floor) until 6 h before expiry), ask the Shelf-Price agent, sell
at its price, then publish outcome.recorded per batch and day.closed to Redis Streams (or POST /events).

python devtools/fake_day.py --day 1 --seed 42 [-v] [--http]      (from services/learning)
"""
import argparse
import asyncio
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from devtools import world  # noqa: E402
from dsd_contracts import (  # noqa: E402
    ARMS,
    ActionRecord,
    AgentTask,
    Batch,
    DayClosed,
    DayContext,
    OutcomeRecorded,
    Proposal,
    expiry_bucket,
    idempotency_key,
    make_event,
    posterior_key,
    situation_text,
    stream_name,
    to_stream,
)

MEMORY = os.getenv("MEMORY_URL", "http://localhost:8005")
LEARNING = os.getenv("LEARNING_URL", "http://localhost:8006")
PRICING = os.getenv("PRICING_AGENT_URL", "http://localhost:8201")
REDIS = os.getenv("REDIS_URL", "redis://localhost:6381/0")


def floor_now(b: dict) -> float:
    return b["floor_price"] if b["hours_to_expiry"] <= 6 else max(b["unit_cost"], b["floor_price"])


async def publish(events, http: httpx.AsyncClient, use_http: bool) -> None:
    if use_http:
        for e in events:
            (await http.post(f"{LEARNING}/events", json=e.model_dump(mode="json"))).raise_for_status()
        return
    import redis.asyncio as aioredis
    r = aioredis.from_url(REDIS)
    for e in events:
        await r.xadd(stream_name(e.type), to_stream(e))
    await r.aclose()


async def run(day: int, seed: int, verbose: bool, use_http: bool) -> None:
    ctx = DayContext(**world.context(seed, day))
    stock = world.stock(seed, day)
    events = []
    async with httpx.AsyncClient(timeout=60) as c:
        for raw in world.batches(seed, day):
            b = Batch.model_validate(raw)
            bucket = expiry_bucket(b.hours_to_expiry)
            lessons = (await c.get(f"{MEMORY}/lessons/search", params={
                "situation": situation_text(b, ctx), "category": b.category, "k": 5})).json()
            keys = [posterior_key(b.category, bucket, a) for a in ARMS]
            posteriors = (await c.get(f"{MEMORY}/posteriors", params=[("keys", k) for k in keys])).json()
            run_id = f"S{seed}-D{day}-{b.batch_id}"
            task = AgentTask(run_id=run_id, batch=b, stock=stock, context=ctx,
                             lessons=[{k: v for k, v in lsn.items() if k not in ("evidence", "category", "times_used")}
                                      for lsn in lessons],
                             posteriors=posteriors, limits={"floor_price": floor_now(raw)})
            r = await c.post(f"{PRICING}/a2a/tasks", json=task.model_dump(mode="json"))
            if r.status_code == 204:
                discount, price, lesson_ids = 0.0, b.list_price, []
            else:
                r.raise_for_status()
                p = Proposal.model_validate(r.json())
                discount, price, lesson_ids = p.discount, p.price, p.lesson_ids
            revenue, sold, wasted = world.outcome(raw, discount)
            if verbose:
                print(f"  {b.batch_id} {b.category:8} {bucket:>5}h -> {discount:.1f} sold {sold}/{b.units} "
                      f"Rs {revenue:7.0f} lessons={lesson_ids}")
            action = ActionRecord(proposal_id=f"p-{run_id}", run_id=run_id, agent="shelf_price", action="markdown",
                                  tier="auto", discount=discount, price=price, lesson_ids=lesson_ids,
                                  approved_by="auto", category=b.category, sim_hour=world.CHECK_HOUR,
                                  hours_to_expiry=b.hours_to_expiry)
            o = OutcomeRecorded(batch_id=b.batch_id, sim_day=day, revenue=revenue, units_sold=sold,
                                units_wasted=wasted, actions=[action])
            events.append(make_event("outcome.recorded", o, idempotency_key(run_id, b.batch_id, "shelf", "outcome")))
        events.append(make_event("day.closed", DayClosed(store_id="store-1", sim_day=day), f"S{seed}:close:{day}"))
        await publish(events, c, use_http)
    print(f"day {day}: published {len(events)} events")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--http", action="store_true", help="POST /events instead of Redis")
    a = ap.parse_args()
    asyncio.run(run(a.day, a.seed, a.verbose, a.http))
