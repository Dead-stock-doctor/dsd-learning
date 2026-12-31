"""learning (C, :8006): nightly observer, critic, curator, curve. Public bodies from dsd_contracts.api."""
import asyncio
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import delete, func, select

from dsd_common.metrics import REGRET, instrument, metrics_response
from dsd_contracts import Event, OutcomeRecorded, payload_of
from dsd_contracts import api as A

from . import maths, nightly, offer_lessons, reports, whatif
from .bus import Consumer
from .clients import inventory, memory
from .db import BatchRegret, DailyRegret, NightlyRun, OfferSeen, Outcome, Session, engine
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
instrument(app, expose=False)


@app.get("/metrics", include_in_schema=False)
async def metrics():
    """Prometheus scrape; first refreshes dsd_regret_per_day from the curve table (D61)."""
    try:
        async with Session() as s:
            rows = (await s.scalars(select(DailyRegret))).all()
        REGRET.clear()
        for r in rows:
            REGRET.labels(sim_day=str(r.sim_day), learning="on" if r.learning_on else "off").set(r.total_regret)
    except Exception as e:  # the database being away must not hide the other metrics
        log.warning(f"regret gauge not refreshed: {type(e).__name__}: {e}")
    return await metrics_response()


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


_facts: dict[str, reports.Facts] = {}  # a batch's cost and list price never change


async def batch_facts(batch_ids: set[str]) -> dict[str, reports.Facts]:
    missing = sorted(batch_ids - set(_facts))
    limit = asyncio.Semaphore(8)

    async def one(batch_id: str) -> None:
        async with limit:
            rec = await inventory.batch(batch_id)
        if rec is not None:
            _facts[batch_id] = reports.Facts(unit_cost=rec.unit_cost, list_price=rec.list_price)

    await asyncio.gather(*(one(b) for b in missing))
    return {b: _facts[b] for b in batch_ids if b in _facts}


@app.get("/reports/daily", response_model=list[A.DailyReport])
async def daily_report(first: Annotated[int, Query(alias="from", ge=1)] = 1,
                       last: Annotated[int | None, Query(alias="to", ge=1)] = None) -> list[A.DailyReport]:
    """Revenue, cost, margin, markdown spend, waste and money recovered against no markdown, per day and learning
    mode (D66). Read-only; every number is a sum over finished batches of a simulated run."""
    async with Session() as s:
        q_out, q_reg = select(Outcome).where(Outcome.sim_day >= first), select(BatchRegret).where(
            BatchRegret.sim_day >= first)
        if last is not None:
            q_out, q_reg = q_out.where(Outcome.sim_day <= last), q_reg.where(BatchRegret.sim_day <= last)
        outcomes, regrets = (await s.scalars(q_out)).all(), (await s.scalars(q_reg)).all()
    facts = await batch_facts({o.batch_id for o in outcomes})
    return reports.daily(outcomes, regrets, facts)


@app.get("/about", response_model=A.LearningAbout)
async def about() -> A.LearningAbout:
    """The seed and when the latest night ran, for the note beside the curve (D65)."""
    async with Session() as s:
        recorded = await s.scalar(select(func.max(NightlyRun.started_at)))
    return A.LearningAbout(seed=settings.sim_seed, recorded_at=recorded)


@app.get("/runs", response_model=list[A.LearningRun])
async def runs() -> list[A.LearningRun]:
    """The finished nights per learning mode (D58): what the Experiments page lists beside the curve."""
    async with Session() as s:
        rows = (await s.scalars(select(DailyRegret).order_by(DailyRegret.sim_day))).all()
    out = []
    for on in (False, True):
        mine = [r for r in rows if r.learning_on is on]
        if mine:
            total = sum(r.total_regret for r in mine)
            out.append(A.LearningRun(learning_on=on, first_day=mine[0].sim_day, last_day=mine[-1].sim_day,
                                     days=len(mine), total_regret=round(total, 2),
                                     mean_regret=round(total / len(mine), 2)))
    return out


def chosen_arm(o: Outcome | None) -> float | None:
    """The day's last shelf-price markdown, as an arm."""
    shelf = [a for a in (o.actions if o else []) if a.get("agent") == "shelf_price"
             and maths.snap_arm(a.get("discount")) is not None]
    return maths.snap_arm(shelf[-1]["discount"]) if shelf else None


async def lesson_details(created: list[str], merged: list[str]) -> list[A.PostMortemLesson]:
    ids = [(lid, "created") for lid in created] + [(lid, "merged") for lid in dict.fromkeys(merged) if lid not in created]
    if not ids:
        return []
    try:
        known = {lv.lesson_id: lv for lv in await memory.all_lessons()}
    except Exception as e:  # memory down: still show the ids
        log.warning(f"post-mortem: memory unavailable ({type(e).__name__})")
        known = {}
    out = []
    for lid, how in ids:
        lv = known.get(lid)
        extra = lv.model_dump(include={"situation", "advice", "suggested_discount", "status"}) if lv else {}
        out.append(A.PostMortemLesson(lesson_id=lid, outcome=how, **extra))
    return out


@app.get("/postmortems/{sim_day}", response_model=A.PostMortem)
async def postmortem(sim_day: int, learning: bool | None = None) -> A.PostMortem:
    """One night (D58): the day's regret in both modes, its 3 worst batches and the critic's lessons. Without
    `learning`, the run with learning on when that night is done, else the one with learning off."""
    async with Session() as s:
        nights = {r.learning_on: r for r in (await s.scalars(select(NightlyRun).where(
            NightlyRun.sim_day == sim_day, NightlyRun.status == "done"))).all()}
        totals = {r.learning_on: r.total_regret for r in (await s.scalars(select(DailyRegret).where(
            DailyRegret.sim_day == sim_day))).all()}
        on = learning if learning is not None else (True in nights or False not in nights)
        night = nights.get(on)
        if night is None:
            raise HTTPException(404, f"no finished night for day {sim_day} with learning {'on' if on else 'off'}")
        worst = (await s.scalars(select(BatchRegret).where(BatchRegret.sim_day == sim_day,
                                                           BatchRegret.learning_on == on)
                                 .order_by(BatchRegret.regret.desc(), BatchRegret.batch_id).limit(3))).all()
        outcomes = {o.batch_id: o for o in (await s.scalars(select(Outcome).where(
            Outcome.sim_day == sim_day, Outcome.learning_on == on,
            Outcome.batch_id.in_([w.batch_id for w in worst])))).all()}
    summary = night.summary or {}
    found = summary.get("lessons") or {}
    rounded = {k: round(v, 2) for k, v in totals.items()}
    return A.PostMortem(
        sim_day=sim_day, learning_on=on, regret_on=rounded.get(True), regret_off=rounded.get(False),
        batches=int(summary.get("batches", 0)), critic=summary.get("critic") if on else None,
        worst_batches=[A.PostMortemBatch(batch_id=w.batch_id, category=w.category, bucket=w.bucket,
                                         actual=round(w.actual, 2), best=round(w.best, 2),
                                         regret=round(w.regret, 2), best_arm=w.best_arm,
                                         chosen_arm=chosen_arm(outcomes.get(w.batch_id))) for w in worst],
        lessons=await lesson_details(found.get("created", []), found.get("merged", [])))


@app.get("/outcomes", response_model=list[A.OutcomeView])
async def outcomes(sim_day: int, learning: bool = True) -> list[A.OutcomeView]:
    """Every batch that finished on that day (sold out or expired) in one learning mode, as recorded (D67): what the
    What-if page compares its simulations with. Read-only."""
    async with Session() as s:
        rows = (await s.scalars(select(Outcome).where(Outcome.sim_day == sim_day, Outcome.learning_on == learning)
                                .order_by(Outcome.batch_id))).all()
    return [A.OutcomeView(learning_on=o.learning_on, sim_day=o.sim_day, batch_id=o.batch_id, category=o.category,
                          revenue=round(o.revenue, 2), units_sold=o.units_sold, units_wasted=o.units_wasted,
                          actions=o.actions or []) for o in rows]


async def known_runs() -> whatif.Known:
    """The recorded days, categories and learning-on batches the question parser may name."""
    async with Session() as s:
        rows = (await s.execute(select(Outcome.learning_on, Outcome.sim_day, Outcome.batch_id, Outcome.category))).all()
    known = whatif.Known()
    for on, day, batch_id, category in rows:
        (known.days_on if on else known.days_off).add(day)
        known.categories.add(category)
        if on:
            known.batches.setdefault(day, set()).add(batch_id)
    return known


@app.post("/whatif/parse", response_model=A.WhatIfParse)
async def whatif_parse(body: A.WhatIfQuestion) -> A.WhatIfParse:
    """The What-if page's question -> exactly one preset or form scenario, checked in code (D67). Runs nothing:
    the page shows the result for the manager to confirm. 503 without Azure OpenAI, 502 when the model fails."""
    try:
        return await whatif.parse(body.question, await known_runs())
    except whatif.Unavailable as e:
        raise HTTPException(e.status, e.message) from None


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


@app.post("/offers/learn/{sim_day}", include_in_schema=False)
async def learn_from_offers(sim_day: int) -> dict:
    """Demo: tonight's lessons from the B2B agent's offers now, without waiting for the day to close (D72)."""
    if not state.learning_on or not settings.storefront_url:
        raise HTTPException(409, "learning is off, or storefront is not configured")
    return await offer_lessons.learn(sim_day)


@app.post("/events", include_in_schema=False)
async def ingest(ev: Event) -> object:
    """HTTP twin of the bus consumer (dev tools, demo). Not deduplicated."""
    return await handle_event(ev)


@app.post("/admin/reset", response_model=A.Ack, include_in_schema=False)
async def reset() -> A.Ack:
    if settings.env != "dev":
        raise HTTPException(403, "reset allowed only when ENV=dev")
    async with Session() as s:
        for t in (Outcome, BatchRegret, NightlyRun, DailyRegret, OfferSeen):
            await s.execute(delete(t))
        await s.commit()
    return A.Ack()
