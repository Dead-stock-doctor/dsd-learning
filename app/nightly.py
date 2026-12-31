"""The nightly job: observer -> critic -> curator -> feedback -> posteriors -> curve."""
import logging

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert

from dsd_common.clock import CLOSE_HOUR
from dsd_contracts import ARMS, Batch, DayContext, OutcomeRecorded, expiry_bucket, situation_text
from dsd_contracts import api as A

from . import critic, maths, offer_lessons
from .clients import inventory, memory, sales, simulator
from .db import BatchRegret, DailyRegret, NightlyRun, Outcome, Session
from .embeddings import embed
from .settings import settings

log = logging.getLogger(__name__)


async def store_outcome(o: OutcomeRecorded, learning_on: bool) -> bool:
    """Store an outcome.recorded payload with its actions. False if it was already stored."""
    if o.actions:
        category, hours = o.actions[0].category, o.actions[0].hours_to_expiry
    else:
        b = await inventory.batch(o.batch_id)
        category, hours = (b.category, b.hours_to_expiry) if b else ("unknown", 24.0)
    row = dict(learning_on=learning_on, sim_day=o.sim_day, batch_id=o.batch_id, category=category,
               hours_to_expiry=hours, bucket=expiry_bucket(hours), revenue=o.revenue, units_sold=o.units_sold,
               units_wasted=o.units_wasted, actions=[a.model_dump(mode="json") for a in o.actions],
               total_revenue=o.total_revenue, total_units_sold=o.total_units_sold)
    async with Session() as s:
        res = await s.execute(insert(Outcome).values(**row).on_conflict_do_nothing().returning(Outcome.batch_id))
        await s.commit()
        return res.first() is not None


async def _claim(sim_day: int, learning_on: bool) -> bool:
    async with Session() as s:
        res = await s.execute(insert(NightlyRun).values(sim_day=sim_day, learning_on=learning_on, status="running")
                              .on_conflict_do_nothing().returning(NightlyRun.sim_day))
        await s.commit()
        return res.first() is not None


async def _finish(sim_day: int, learning_on: bool, summary: dict | None) -> None:
    async with Session() as s:
        row = await s.get(NightlyRun, (learning_on, sim_day))
        if summary is None:
            await s.delete(row)  # failed: release the claim so it can be retried
        else:
            row.status, row.summary = "done", summary
        await s.commit()


async def from_hours(sim_day: int, outcomes: list[Outcome]) -> dict[str, int | None]:
    """Each batch's replay start (D45): the hour its last same-day shelf markdown reached shoppers, else opening."""
    out = {}
    for o in outcomes:
        rec = await inventory.batch(o.batch_id) if settings.replay_from_decision else None
        out[o.batch_id] = (maths.replay_from_hour(sim_day, o.actions, rec.expires_at, CLOSE_HOUR)
                           if rec is not None else None)
    return out


async def observe(sim_day: int, outcomes: list[Outcome], learning_on: bool) -> list[BatchRegret]:
    starts = await from_hours(sim_day, outcomes)
    by_arm = {arm: await simulator.replay(sim_day, starts, arm) for arm in ARMS}
    rows = []
    for o in outcomes:
        rec = {a: by_arm[a].get(o.batch_id, 0.0) for a in ARMS}
        arm, best = maths.best_arm(rec)
        rows.append(BatchRegret(learning_on=learning_on, sim_day=sim_day, batch_id=o.batch_id, category=o.category,
                                bucket=o.bucket, actual=o.revenue, best=best, best_arm=arm, regret=best - o.revenue,
                                recovery_by_arm={str(a): v for a, v in rec.items()}))
    return rows


async def situation_for(o: Outcome, ctx: DayContext, rec: A.BatchRecord | None) -> tuple[str, dict]:
    """sim.situation_text for the batch as it was when acted on (hours from the first action)."""
    if rec is not None:
        batch = Batch.model_validate(rec.model_dump(exclude={"status"}) | {"hours_to_expiry": o.hours_to_expiry})
        detail = batch.model_dump(mode="json")
    else:  # inventory unreachable: only the fields situation_text reads
        batch = Batch.model_construct(category=o.category, hours_to_expiry=o.hours_to_expiry)
        detail = {"batch_id": o.batch_id, "category": o.category, "hours_to_expiry": o.hours_to_expiry}
    return situation_text(batch, ctx), detail


def allowed_for(o: Outcome, rec: A.BatchRecord) -> list[float]:
    """The discounts the orchestrator's guardrails allow for this batch when it was acted on."""
    return maths.allowed_arms(rec.list_price, rec.unit_cost, rec.floor_price, o.hours_to_expiry,
                              settings.max_cut, settings.below_cost_within_hours)


def lesson_candidates(regrets: list[BatchRegret], allowed: dict[str, list[float]]) -> list[dict]:
    """Batches where an allowed discount beat what was done, biggest gain first (at most TOP_REGRET_BATCHES).

    A lesson that suggests a discount the guardrails block can never be followed, so the critic only sees
    the allowed arms: best_arm, best and regret are recomputed over them."""
    out = []
    for r in regrets:
        arms = allowed.get(r.batch_id)
        if not arms:
            continue
        rec = {float(a): v for a, v in r.recovery_by_arm.items()}
        found = maths.best_allowed(rec, arms)
        if found is None or found[1] - r.actual <= 0:
            continue
        out.append({"regret_row": r, "allowed_discounts": arms, "best_arm": found[0], "best": found[1],
                    "regret": found[1] - r.actual,
                    "recovery_by_arm": {str(a): v for a, v in rec.items() if a in arms}})
    return sorted(out, key=lambda c: c["regret"], reverse=True)[:maths.TOP_REGRET_BATCHES]


def same_lesson(hits: list[dict], draft: critic.LessonDraft, situation: str) -> dict | None:
    """The existing lesson this draft repeats, if any.

    Similarity alone is not enough: situations are one template, so rain and clear days score above 0.90, and a
    draft for 40% must not count as evidence for 20%."""
    return next((h for h in hits if h["similarity"] > maths.DEDUP_SIMILARITY and h["situation"] == situation
                 and h["suggested_discount"] == draft.suggested_discount), None)


def confirmations(batches: list[dict], drafts: list[critic.LessonDraft], existing: list[dict]) -> list[critic.LessonDraft]:
    """Candidates that tonight's replay supports again, drafted by code when the critic did not repeat them.

    The model is told not to repeat existing lessons, so without this no candidate would ever go active."""
    candidates = {(e["situation"], e["suggested_discount"]) for e in existing if e["status"] == "candidate"}
    situations = {b["batch_id"]: b["situation"] for b in batches}
    drafted = {(situations[d.batch_id], d.suggested_discount) for d in drafts}
    return [d for d in critic.rule_based(batches)
            if (key := (situations[d.batch_id], d.suggested_discount)) in candidates and key not in drafted]


async def release_interrupted() -> None:
    """At start-up, before events are read: a night cut short by a crash must run again, not count as done."""
    async with Session() as s:
        await s.execute(delete(NightlyRun).where(NightlyRun.status == "running"))
        await s.commit()


async def curate(drafts: list[critic.LessonDraft], situations: dict[str, str]) -> dict:
    created, merged = [], []
    try:  # before anything is stored
        vectors = {s: await embed(s) for s in {situations[d.batch_id] for d in drafts}}
    except Exception as e:  # a refused key must not stop regret, feedback and posteriors night after night
        log.error(f"embeddings failed ({type(e).__name__}: {e}); no lessons tonight")
        return {"created": [], "merged": [], "error": type(e).__name__}
    for d in drafts:
        situation = situations[d.batch_id]
        vec = vectors[situation]
        near = same_lesson(await memory.nearest(vec, d.category), d, situation)
        if near:
            # Same lesson from an earlier night (not one created tonight): memory puts a candidate on probation.
            await memory.add_evidence(near["lesson_id"], d.evidence, corroborated=near["lesson_id"] not in created)
            merged.append(near["lesson_id"])
        else:
            body = A.LessonCreate(situation=situation, advice=d.advice, evidence=d.evidence,
                                  suggested_discount=d.suggested_discount, category=d.category)
            created.append((await memory.create_lesson(body, vec)).lesson_id)
    return {"created": created, "merged": merged}


async def send_feedback(outcomes: list[Outcome], regrets: dict[str, BatchRegret],
                        allowed: dict[str, list[float]]) -> dict:
    """Each lesson cited by a shelf-price markdown is judged by replay on that batch: success if the arm it led
    to earned within FEEDBACK_TOLERANCE of the best allowed arm (no regret at all is a success). Comparing with an
    earlier batch on another day, as before, mostly measured the weather."""
    sent = {"success": 0, "failure": 0, "skipped": 0}
    for o in outcomes:
        verdicts: dict[str, bool | None] = {}
        for a in o.actions:
            arm = maths.snap_arm(a.get("discount")) if a.get("agent") == "shelf_price" else None
            for lid in a.get("lesson_ids") or []:
                r = regrets.get(o.batch_id)
                if arm is None or r is None:
                    verdicts.setdefault(lid, None)
                elif r.regret <= 0:
                    verdicts[lid] = True
                elif o.batch_id in allowed:
                    rec = {float(k): v for k, v in r.recovery_by_arm.items()}
                    verdicts[lid] = maths.lesson_verdict(arm, rec, allowed[o.batch_id])
                else:
                    verdicts.setdefault(lid, None)
        for lid, ok in sorted(verdicts.items()):
            if ok is None:
                sent["skipped"] += 1
            elif await memory.feedback(lid, ok):
                sent["success" if ok else "failure"] += 1
    return sent


def credit_arms(regrets: list[BatchRegret], allowed: dict[str, list[float]]) -> dict[str, float | None]:
    """batch_id -> arm to credit: the best allowed replayed arm when it beat what was done. None: unknown
    (inventory unreachable for a batch with regret), so no update. Missing: what was done was best."""
    out: dict[str, float | None] = {}
    for r in regrets:
        if r.regret <= 0:
            continue
        arms = allowed.get(r.batch_id)
        if arms is None:
            out[r.batch_id] = None
            continue
        found = maths.best_allowed({float(a): v for a, v in r.recovery_by_arm.items()}, arms)
        if found is not None and found[1] > r.actual:
            out[r.batch_id] = found[0]
    return out


def replay_items(outcomes: list[Outcome], credit: dict[str, float | None]) -> list[tuple]:
    """(category, bucket, arm used, arm to credit) per batch, at the bucket of its last shelf-price markdown."""
    items = []
    for o in outcomes:
        shelf = [a for a in o.actions if a.get("agent") == "shelf_price" and maths.snap_arm(a.get("discount")) is not None]
        used = maths.snap_arm(shelf[-1]["discount"]) if shelf else None
        hours = shelf[-1]["hours_to_expiry"] if shelf else o.hours_to_expiry
        arm = credit.get(o.batch_id, used)
        if arm is not None:
            items.append((o.category, expiry_bucket(hours), used, arm))
    return items


async def update_posteriors(outcomes: list[Outcome], credit: dict[str, float | None]) -> int:
    if settings.posterior_update == "sell_through":
        deltas = maths.posterior_deltas([{"units_sold": o.units_sold, "units_wasted": o.units_wasted,
                                          "actions": o.actions} for o in outcomes])
    else:
        deltas = maths.replay_best_deltas(replay_items(outcomes, credit))
    current = await memory.get_posteriors(sorted(deltas))
    await memory.put_posteriors(maths.apply_deltas(current, deltas, settings.posterior_decay))
    return len(deltas)


def decision_bucket(o: Outcome) -> str:
    """The expiry bucket of a batch's last shelf-price markdown (the decision learning credits), else the outcome's."""
    shelf = [a for a in o.actions if a.get("agent") == "shelf_price" and maths.snap_arm(a.get("discount")) is not None]
    return expiry_bucket(shelf[-1]["hours_to_expiry"] if shelf else o.hours_to_expiry)


async def update_sell_through(sim_day: int, outcomes: list[Outcome], regrets: list[BatchRegret]) -> int:
    """Per-arm sell-through rates from tonight's replay, for agents' rupee forecasts (expected_recovery): of the units
    left when the last markdown started, the share the shelf sells. Skips a batch whose sale events are incomplete."""
    sold_today = await sales.of_day(sim_day)
    if sold_today is None:
        return 0
    by_id, items = {r.batch_id: r for r in regrets}, []
    for o in outcomes:
        r = by_id.get(o.batch_id)
        rec = await inventory.batch(o.batch_id) if r else None
        if r is None or rec is None:
            continue
        sold = sold_today.get(o.batch_id, [])
        if sum(x.units for x in sold) != o.units_sold:
            log.warning(f"sell-through: {o.batch_id} sold {o.units_sold} but its events differ; skipped")
            continue
        start = (maths.replay_from_hour(sim_day, o.actions, rec.expires_at, CLOSE_HOUR)
                 if settings.replay_from_decision else None)
        left, by_arm = maths.shelf_units_by_arm(o.units_sold + o.units_wasted, rec.list_price,
                                                {float(k): v for k, v in r.recovery_by_arm.items()}, sold, start)
        items.append((o.category, decision_bucket(o), left, by_arm))
    deltas = maths.sell_through_deltas(items)
    if deltas:
        current = await memory.get_posteriors(sorted(deltas))
        await memory.put_posteriors(maths.apply_deltas(current, deltas, settings.posterior_decay))
    return len(deltas)


async def learn(sim_day: int, outcomes: list[Outcome], regrets: list[BatchRegret], run_id: str,
                learning_on: bool) -> dict:
    by_id = {r.batch_id: r for r in regrets}
    o_by_id = {o.batch_id: o for o in outcomes}
    records, allowed = {}, {}
    for r in regrets:
        if r.regret > 0 and (rec := await inventory.batch(r.batch_id)) is not None:
            records[r.batch_id], allowed[r.batch_id] = rec, allowed_for(o_by_id[r.batch_id], rec)
    top = lesson_candidates(regrets, allowed)
    ctx = await simulator.day_context(sim_day) or DayContext.model_construct(
        sim_day=sim_day, hour=0, weather="unknown", event=None, is_payday=False)
    situations, batches = {}, []
    for c in top:
        r = c["regret_row"]
        o = o_by_id[r.batch_id]
        situations[r.batch_id], detail = await situation_for(o, ctx, records[r.batch_id])
        batches.append({"batch_id": r.batch_id, "sim_day": sim_day, "situation": situations[r.batch_id],
                        "batch": detail, "context": ctx.model_dump(mode="json"), "category": r.category,
                        "bucket": r.bucket, "actions": o.actions, "units_sold": o.units_sold,
                        "units_wasted": o.units_wasted, "actual": r.actual, "best": c["best"],
                        "best_arm": c["best_arm"], "regret": c["regret"], "recovery_by_arm": c["recovery_by_arm"],
                        "allowed_discounts": c["allowed_discounts"]})
    existing = []
    for cat in sorted({b["category"] for b in batches}):
        existing += [lv.model_dump(include={"situation", "advice", "suggested_discount", "category", "status"})
                     for lv in await memory.lessons(cat)]
    drafts, source = await critic.critique(batches, existing, run_id)
    drafts += confirmations(batches, drafts, existing)
    return {"critic": source, "lessons": await curate(drafts, situations),
            "feedback": await send_feedback(outcomes, by_id, allowed),
            "posterior_keys": await update_posteriors(outcomes, credit_arms(regrets, allowed)),
            "sell_through_keys": await update_sell_through(sim_day, outcomes, regrets)}


async def run(sim_day: int, learning_on: bool) -> A.NightlyResult:
    """Idempotent per (sim_day, learning_on): a second call returns status 'skipped' and changes nothing."""
    run_id = f"nightly:{'on' if learning_on else 'off'}:{sim_day}"
    if not await _claim(sim_day, learning_on):
        log.info(f"nightly day {sim_day} already done", extra={"run_id": run_id})
        return A.NightlyResult(sim_day=sim_day, status="skipped")
    try:
        async with Session() as s:
            outcomes = list((await s.scalars(select(Outcome).where(
                Outcome.sim_day == sim_day, Outcome.learning_on == learning_on).order_by(Outcome.batch_id))).all())
        regrets = await observe(sim_day, outcomes, learning_on) if outcomes else []
        total = sum(r.regret for r in regrets)
        async with Session() as s:
            await s.execute(delete(BatchRegret).where(BatchRegret.sim_day == sim_day,
                                                      BatchRegret.learning_on == learning_on))
            s.add_all(regrets)
            await s.commit()
        summary: dict = {"sim_day": sim_day, "learning_on": learning_on, "batches": len(outcomes),
                         "total_regret": round(total, 2)}
        if learning_on and outcomes:
            summary |= await learn(sim_day, outcomes, regrets, run_id, learning_on)
        if learning_on and settings.storefront_url:  # D72: what the B2B agent's offers taught; never raises
            summary["offer_lessons"] = await offer_lessons.learn(sim_day)
        async with Session() as s:  # the curve point appears only once learning is complete
            await s.merge(DailyRegret(sim_day=sim_day, learning_on=learning_on, total_regret=total))
            await s.commit()
        await _finish(sim_day, learning_on, summary)
        log.info(f"nightly done: {summary}", extra={"run_id": run_id})
        return A.NightlyResult(sim_day=sim_day, status="done")
    except Exception:
        await _finish(sim_day, learning_on, None)
        log.exception("nightly failed", extra={"run_id": run_id})
        raise
