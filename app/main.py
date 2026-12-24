"""learning (C, :8006): nightly observer, critic, curator, curve. Public bodies from dsd_contracts.api."""
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from sqlalchemy import delete, select

from dsd_contracts import Event, OutcomeRecorded, payload_of
from dsd_contracts import api as A

from . import nightly
from .bus import Consumer
from .db import BatchRegret, DailyRegret, NightlyRun, Outcome, Session, engine
from .logging_setup import setup_logging
from .settings import settings

SERVICE = "learning"
log = setup_logging(SERVICE, settings.log_level)


class State:
    learning_on: bool = settings.learning_enabled


state = State()
_locks: dict[tuple[int, bool], asyncio.Lock] = {}


async def run_nightly(sim_day: int) -> A.NightlyResult:
    key = (sim_day, state.learning_on)
    async with _locks.setdefault(key, asyncio.Lock()):
        return await nightly.run(sim_day, state.learning_on)


async def handle_event(ev: Event) -> object:
    if ev.type == "outcome.recorded":
        p = payload_of(ev)
        assert isinstance(p, OutcomeRecorded)
        return {"stored": await nightly.store_outcome(p, state.learning_on)}
    if ev.type == "day.closed":
        return await run_nightly(int(ev.payload["sim_day"]))
    return {"ignored": ev.type}


@asynccontextmanager
async def lifespan(_app):
    consumer = None
    if settings.bus_enabled:
        await nightly.release_interrupted()
        consumer = Consumer(settings.redis_url, "learning", ["outcome.recorded", "day.closed"], handle_event)
        consumer.start()
    yield
    if consumer:
        await consumer.stop()
    await engine.dispose()


app = FastAPI(title=SERVICE, description="learning-service: nightly observer, critic, curator, curve",
              lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


@app.get("/curve", response_model=list[A.CurvePoint])
async def curve() -> list[A.CurvePoint]:
    async with Session() as s:
        rows = (await s.scalars(select(DailyRegret).order_by(DailyRegret.sim_day))).all()
    days: dict[int, dict] = {}
    for r in rows:
        days.setdefault(r.sim_day, {"regret_on": None, "regret_off": None})[
            "regret_on" if r.learning_on else "regret_off"] = round(r.total_regret, 2)
    return [A.CurvePoint(sim_day=d, **v) for d, v in sorted(days.items())]


@app.post("/mode", response_model=A.ModeIn)
async def set_mode(body: A.ModeIn) -> A.ModeIn:
    state.learning_on = body.learning
    log.info(f"learning mode -> {body.learning}")
    return A.ModeIn(learning=state.learning_on)


@app.post("/nightly/{sim_day}", response_model=A.NightlyResult)
async def trigger_nightly(sim_day: int) -> A.NightlyResult:
    """Manual trigger (tests, demo): the same job day.closed runs."""
    return await run_nightly(sim_day)


# ---- internal to Person C (dev tools, demo, experiment); not part of api.py ----
@app.get("/mode", response_model=A.ModeIn, include_in_schema=False)
async def get_mode() -> A.ModeIn:
    return A.ModeIn(learning=state.learning_on)


@app.get("/nightly/{sim_day}", include_in_schema=False)
async def nightly_summary(sim_day: int) -> dict:
    async with Session() as s:
        row = await s.get(NightlyRun, (state.learning_on, sim_day))
    if row is None:
        raise HTTPException(404, "no nightly run for this day in the current mode")
    return {"status": row.status, "summary": row.summary}


@app.get("/regret/{sim_day}", include_in_schema=False)
async def regret(sim_day: int) -> list[dict]:
    async with Session() as s:
        rows = (await s.scalars(select(BatchRegret).where(BatchRegret.sim_day == sim_day,
                                                          BatchRegret.learning_on == state.learning_on)
                                .order_by(BatchRegret.regret.desc()))).all()
    return [{k: getattr(r, k) for k in ("batch_id", "category", "bucket", "actual", "best", "best_arm", "regret")}
            for r in rows]


@app.post("/events", include_in_schema=False)
async def ingest(ev: Event) -> object:
    """HTTP twin of the bus consumer (dev tools, demo). Not deduplicated."""
    return await handle_event(ev)


@app.post("/admin/reset", response_model=A.Ack, include_in_schema=False)
async def reset() -> A.Ack:
    if settings.env != "dev":
        raise HTTPException(403, "reset allowed only when ENV=dev")
    async with Session() as s:
        for t in (Outcome, BatchRegret, NightlyRun, DailyRegret):
            await s.execute(delete(t))
        await s.commit()
    return A.Ack()
