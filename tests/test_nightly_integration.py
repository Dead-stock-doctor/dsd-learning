import pytest
import respx

from dsd_contracts import ActionRecord, DayClosed, OutcomeRecorded, idempotency_key, make_event
from dsd_contracts import api as A
from tests.fakes import FakeMemory, FakeSimulator, demand, fake_inventory, recovery

pytestmark = pytest.mark.integration
SITUATION = "dairy | 6-12h to expiry | rain | event=none | payday=no"


@pytest.fixture
def fakes():
    mem, sim = FakeMemory(), FakeSimulator()
    with respx.mock(assert_all_called=False) as m:
        m.route(host="memory").mock(side_effect=mem)
        m.route(host="simulator").mock(side_effect=sim)
        m.route(host="inventory").mock(side_effect=fake_inventory)
        yield mem, sim


def outcome(day, batch, arm, lesson_ids=()):
    sold = round(40 * demand(arm))
    action = ActionRecord(proposal_id=f"p-{batch}", run_id=f"r{day}", agent="shelf_price", action="markdown",
                          tier="auto", discount=arm, price=round(60 * (1 - arm), 2), lesson_ids=list(lesson_ids),
                          approved_by="auto", category="dairy", sim_hour=18, hours_to_expiry=10.0)
    return OutcomeRecorded(batch_id=batch, sim_day=day, revenue=round(60 * (1 - arm) * sold, 2), units_sold=sold,
                           units_wasted=40 - sold, actions=[action])


def post_outcome(client, o):
    ev = make_event("outcome.recorded", o, idempotency_key(f"r{o.sim_day}", o.batch_id, "shelf", 1))
    return client.post("/events", json=ev.model_dump(mode="json")).json()


def close_day(client, day):
    ev = make_event("day.closed", DayClosed(store_id="store-1", sim_day=day), f"close:{day}")
    return client.post("/events", json=ev.model_dump(mode="json")).json()


def test_nightly_lessons_posteriors_regret_then_idempotent(client, fakes):
    mem, sim = fakes
    for i, arm in enumerate([0.0, 0.0, 0.1]):
        assert post_outcome(client, outcome(1, f"D1-B{i}", arm)) == {"stored": True}
    assert post_outcome(client, outcome(1, "D1-B0", 0.0)) == {"stored": False}
    assert close_day(client, 1) == {"sim_day": 1, "status": "done"}
    assert sim.replays == 6
    summary = client.get("/nightly/1").json()["summary"]
    assert summary["critic"] == "rules" and summary["batches"] == 3
    # 3 drafts share one situation -> 1 new candidate, 2 merged as evidence
    assert len(summary["lessons"]["created"]) == 1 and len(summary["lessons"]["merged"]) == 2
    [lesson] = mem.lessons.values()
    assert lesson["situation"] == SITUATION and lesson["suggested_discount"] == 0.3
    assert lesson["status"] == "candidate" and lesson["evidence"].count("regret") == 3
    # replay-best: 30% (best allowed: Rs 42 >= cost 38) is credited for all 3 batches; the arms used are not
    assert {k for k in mem.posteriors if not k.startswith("st:")} == {"dairy:6-12:0", "dairy:6-12:10", "dairy:6-12:30"}
    assert mem.posteriors["dairy:6-12:30"] == {"alpha": 7.0, "beta": 1.0}   # POSTERIOR_STEP 2, three batches
    assert mem.posteriors["dairy:6-12:0"] == {"alpha": 1.0, "beta": 5.0}
    assert mem.posteriors["dairy:6-12:10"] == {"alpha": 1.0, "beta": 3.0}
    regret = client.get("/regret/1").json()
    assert regret[0]["best_arm"] == 0.3 and regret[0]["regret"] == pytest.approx(recovery(0.3) - 60 * 12)
    [point] = [A.CurvePoint.model_validate(p) for p in client.get("/curve").json()]
    assert point.sim_day == 1 and point.regret_on > 0 and point.regret_off is None

    snap = (dict(mem.lessons), dict(mem.posteriors), list(mem.feedback), sim.replays, client.get("/curve").json())
    assert client.post("/nightly/1").json() == {"sim_day": 1, "status": "skipped"}
    assert close_day(client, 1)["status"] == "skipped"
    assert (dict(mem.lessons), dict(mem.posteriors), list(mem.feedback), sim.replays,
            client.get("/curve").json()) == snap

    # day 2: an action cited the lesson and did better than day 1's latest regret -> success feedback
    post_outcome(client, outcome(2, "D2-B0", 0.3, lesson_ids=[lesson["lesson_id"]]))
    assert client.post("/nightly/2").json()["status"] == "done"
    assert client.get("/nightly/2").json()["summary"]["feedback"] == {"success": 1, "failure": 0, "skipped": 0}
    assert mem.feedback == [(lesson["lesson_id"], True)]


def test_learning_off_stores_regret_only(client, fakes):
    mem, _ = fakes
    assert client.post("/mode", json={"learning": False}).json() == {"learning": False}
    post_outcome(client, outcome(1, "B", 0.0))
    client.post("/nightly/1")
    assert mem.lessons == {} and mem.posteriors == {}
    assert client.get("/curve").json() == [{"sim_day": 1, "regret_on": None, "regret_off": recovery(0.3) - 720.0}]


def stored_lesson(lid: str) -> dict:
    from app.embeddings import hash_embed
    return {"embedding": hash_embed(f"other lesson {lid}"), "lesson_id": lid, "situation": SITUATION, "advice": "When x, y", "evidence": "e", "category": "dairy",
            "suggested_discount": 0.3, "alpha": 1.0, "beta": 1.0, "status": "active", "times_used": 0}


def test_feedback_judges_cited_lessons_by_replay(client, fakes):
    """30% is the best allowed arm (Rs 1512): a lesson that led there succeeds; 20% (Rs 1344, 11% short) fails."""
    mem, _ = fakes
    for lid in ("GOOD", "BAD"):
        mem.lessons[lid] = stored_lesson(lid)
    post_outcome(client, outcome(1, "B1", 0.3, lesson_ids=["GOOD"]))
    post_outcome(client, outcome(1, "B2", 0.2, lesson_ids=["BAD"]))
    client.post("/nightly/1")
    assert sorted(mem.feedback) == [("BAD", False), ("GOOD", True)]
    assert client.get("/nightly/1").json()["summary"]["feedback"] == {"success": 1, "failure": 1, "skipped": 0}


def test_feedback_skips_a_lesson_cited_only_by_a_bundle(client, fakes):
    mem, _ = fakes
    mem.lessons["L"] = stored_lesson("L")
    o = outcome(1, "B", 0.0)
    o.actions = [o.actions[0].model_copy(update={"agent": "bundle", "action": "bundle", "discount": 0.0968,
                                                  "lesson_ids": ["L"]})]
    post_outcome(client, o)
    client.post("/nightly/1")
    assert mem.feedback == [] and client.get("/nightly/1").json()["summary"]["feedback"]["skipped"] == 1


def test_simulator_failure_releases_claim(client, fakes, monkeypatch):
    from app.clients import simulator

    async def boom(*a, **k):
        raise RuntimeError("sim down")
    post_outcome(client, outcome(5, "B", 0.0))
    real = simulator.replay
    monkeypatch.setattr(simulator, "replay", boom)
    with pytest.raises(RuntimeError):
        client.post("/nightly/5")
    monkeypatch.setattr(simulator, "replay", real)
    assert client.post("/nightly/5").json()["status"] == "done"


def test_sell_through_mode_keeps_the_briefs_update(client, fakes, monkeypatch):
    from app.settings import settings
    monkeypatch.setattr(settings, "posterior_update", "sell_through")
    mem, _ = fakes
    for i, arm in enumerate([0.0, 0.0, 0.1]):
        post_outcome(client, outcome(1, f"D1-B{i}", arm))
    close_day(client, 1)
    assert {k for k in mem.posteriors if not k.startswith("st:")} == {"dairy:6-12:0", "dairy:6-12:10"}
    assert mem.posteriors["dairy:6-12:0"]["alpha"] == pytest.approx(1 + 2 * 2 * 12 / 40)


def test_replay_starts_after_the_last_markdown_of_the_day(client, fakes):
    _, sim = fakes
    o = outcome(1, "B", 0.3)
    o.actions = [o.actions[0].model_copy(update={"sim_hour": 18, "hours_to_expiry": 14.0})]   # expires day 2 08:00
    post_outcome(client, o)
    post_outcome(client, outcome(1, "C", 0.3))       # its markdown's 10 h does not match day 1 18:00: from opening
    client.post("/nightly/1")
    assert sim.from_hours == {"B": 19, "C": None}


def test_replay_from_opening_when_turned_off(client, fakes, monkeypatch):
    from app.settings import settings
    monkeypatch.setattr(settings, "replay_from_decision", False)
    _, sim = fakes
    o = outcome(1, "B", 0.3)
    o.actions = [o.actions[0].model_copy(update={"sim_hour": 18, "hours_to_expiry": 14.0})]
    post_outcome(client, o)
    client.post("/nightly/1")
    assert sim.from_hours == {"B": None}


def sales_of(monkeypatch, by_batch):
    from app.clients import sales

    async def of_day(sim_day):
        return None if by_batch is None else {b: [sales.SoldUnits(*x) for x in s] for b, s in by_batch.items()}
    monkeypatch.setattr(sales, "of_day", of_day)


def test_nightly_learns_sell_through_rates_for_every_arm(client, fakes, monkeypatch):
    mem, _ = fakes
    post_outcome(client, outcome(1, "B", 0.3))
    sales_of(monkeypatch, {"B": [(12, 36, 42.0, "shelf")]})
    client.post("/nightly/1")
    st = {k: v for k, v in mem.posteriors.items() if k.startswith("st:")}
    assert len(st) == 6                                                  # every replayed arm
    # fakes: 40 units at list 60; demand(arm) = 0.3 + 2 x arm of the batch sells, all of it from 35% off.
    assert st["st:dairy:6-12:0"]["alpha"] == pytest.approx(1 + 2 * 0.3)
    assert st["st:dairy:6-12:50"] == {"alpha": 3.0, "beta": 1.0}
    assert client.get("/nightly/1").json()["summary"]["sell_through_keys"] == 6


@pytest.mark.parametrize("known", [None, {}, {"B": [(12, 35, 42.0, "shelf")]}])
def test_no_sell_through_rates_when_sales_are_unknown_or_incomplete(client, fakes, monkeypatch, known):
    mem, _ = fakes
    post_outcome(client, outcome(1, "B", 0.3))                           # 36 sold
    sales_of(monkeypatch, known)
    client.post("/nightly/1")
    assert not [k for k in mem.posteriors if k.startswith("st:")]
    assert "dairy:6-12:30" in mem.posteriors                             # the rest of the night still ran


def test_postmortem_names_the_worst_batches_and_the_nights_lessons(client, fakes):
    """D58: regret in both modes, the 3 worst batches with the arm used and the best one, the critic's lessons."""
    mem, _ = fakes
    for i, arm in enumerate([0.0, 0.0, 0.1, 0.3]):
        post_outcome(client, outcome(1, f"D1-B{i}", arm))
    client.post("/nightly/1")
    pm = A.PostMortem.model_validate(client.get("/postmortems/1").json())
    assert pm.learning_on is True and pm.batches == 4 and pm.critic == "rules"
    assert pm.regret_on == pytest.approx(2 * (recovery(0.3) - 720.0) + recovery(0.3) - recovery(0.1), abs=0.01)
    assert pm.regret_off is None
    assert [b.batch_id for b in pm.worst_batches] == ["D1-B0", "D1-B1", "D1-B2"]
    assert [(b.chosen_arm, b.best_arm) for b in pm.worst_batches] == [(0.0, 0.3), (0.0, 0.3), (0.1, 0.3)]
    [lesson] = mem.lessons.values()
    assert [(x.lesson_id, x.outcome, x.situation, x.suggested_discount, x.status) for x in pm.lessons] == [
        (lesson["lesson_id"], "created", SITUATION, 0.3, "candidate")]

    # the same day with learning off: regret only, and both values side by side
    client.post("/mode", json={"learning": False})
    post_outcome(client, outcome(1, "D1-B0", 0.0))
    client.post("/nightly/1")
    off = A.PostMortem.model_validate(client.get("/postmortems/1", params={"learning": False}).json())
    assert off.learning_on is False and off.critic is None and off.lessons == []
    assert off.regret_off == pytest.approx(recovery(0.3) - 720.0) and off.regret_on == pm.regret_on
    assert client.get("/postmortems/1").json()["learning_on"] is True  # on is shown first when both exist
    assert client.get("/postmortems/2").status_code == 404

    runs = [A.LearningRun.model_validate(r) for r in client.get("/runs").json()]
    assert [(r.learning_on, r.first_day, r.last_day, r.days) for r in runs] == [(False, 1, 1, 1), (True, 1, 1, 1)]
    assert runs[1].mean_regret == pm.regret_on

    about = A.LearningAbout.model_validate(client.get("/about").json())
    assert about.seed == 42 and about.recorded_at is not None  # the note beside the curve (D65)


def test_postmortem_still_answers_when_memory_lost_the_lesson(client, fakes):
    mem, _ = fakes
    post_outcome(client, outcome(1, "B", 0.0))
    client.post("/nightly/1")
    mem.lessons.clear()  # memory was reset since
    [lesson] = client.get("/postmortems/1").json()["lessons"]
    assert lesson["outcome"] == "created" and lesson["situation"] is None and lesson["status"] is None


def test_about_before_any_night_has_no_recording_date(client):
    about = A.LearningAbout.model_validate(client.get("/about").json())
    assert (about.seed, about.recorded_at) == (42, None)


def test_daily_report_adds_up_the_nights_outcomes_and_replays(client, fakes):
    """D66 end to end: outcomes and the 0 % replay stored by the night, unit cost from inventory."""
    # D68: each batch also sold 5 units at list price (Rs 300) on an earlier day
    outcomes = [o.model_copy(update={"total_revenue": o.revenue + 300.0, "total_units_sold": o.units_sold + 5})
                for o in (outcome(1, "D1-B0", 0.0), outcome(1, "D1-B1", 0.2))]
    for o in outcomes:
        post_outcome(client, o)
    close_day(client, 1)
    baseline = 2 * recovery(0.0)  # the fake simulator's replay at 0 % off, for each batch
    [day] = client.get("/reports/daily", params={"from": 1, "to": 1}).json()
    revenue = sum(o.total_revenue for o in outcomes)
    sold = sum(o.total_units_sold for o in outcomes)
    assert (day["sim_day"], day["learning_on"], day["batches"], day["full_sales"]) == (1, True, 2, True)
    assert day["revenue"] == pytest.approx(revenue)
    assert day["cost_of_goods"] == pytest.approx(sold * 38.0)
    assert day["gross_margin"] == pytest.approx(revenue - sold * 38.0)
    assert day["markdown_spend"] == pytest.approx(sold * 60.0 - revenue)
    assert day["waste_value"] == pytest.approx(sum(o.units_wasted for o in outcomes) * 38.0)
    # the replay covers the last day only, so recovery compares that day's sales
    assert day["recovered_vs_baseline"] == pytest.approx(sum(o.revenue for o in outcomes) - baseline)
    assert client.get("/reports/daily", params={"from": 2}).json() == []
    assert client.get("/reports/daily", params={"from": 0}).status_code == 422
