from datetime import UTC

import pytest

from app import critic, maths
from dsd_contracts import Beta


def test_best_arm_tie_prefers_smaller_cut():
    assert maths.best_arm({0.0: 10, 0.1: 30, 0.2: 30}) == (0.1, 30)


def act(discount, category="dairy", hours=10.0):
    return {"discount": discount, "category": category, "hours_to_expiry": hours}


def test_posterior_deltas_use_each_actions_key():
    outs = [{"units_sold": 30, "units_wasted": 10, "actions": [act(0.2), act(None), act(0.3, hours=3)]},
            {"units_sold": 0, "units_wasted": 0, "actions": [act(0.2)]}]
    d = maths.posterior_deltas(outs)
    assert d == {"dairy:6-12:20": (pytest.approx(1.5), pytest.approx(0.5)),   # POSTERIOR_STEP 2 x sold .75
                 "dairy:0-6:30": (pytest.approx(1.5), pytest.approx(0.5))}
    new = maths.apply_deltas({"dairy:6-12:20": Beta(alpha=2, beta=2)}, d)
    assert new["dairy:6-12:20"] == Beta(alpha=3.5, beta=2.5) and new["dairy:0-6:30"] == Beta(alpha=2.5, beta=1.5)


def test_snap_arm():
    assert maths.snap_arm(0.3) == 0.3 and maths.snap_arm(0.35) is None and maths.snap_arm(None) is None


def test_rule_based_critic():
    b = {"batch_id": "B1", "sim_day": 1, "category": "dairy", "bucket": "6-12", "actions": [{"discount": 0.0}],
         "actual": 100, "best": 400, "best_arm": 0.3, "regret": 300}
    [d] = critic.rule_based([b])
    assert d.suggested_discount == 0.3 and d.batch_id == "B1" and "When" in d.advice and "B1" in d.evidence


async def test_critique_drops_drafts_for_unknown_batches():
    assert await critic.critique([], [], "r") == ([], "none")
    assert critic._clean([critic.LessonDraft(batch_id="X", advice="a", evidence="e", suggested_discount=0.3,
                                             category="c")], [{"batch_id": "B1"}]) == []


# --- lessons suggest only discounts the orchestrator's guardrails allow ---

def test_allowed_arms_respect_cost_until_near_expiry():
    # milk: list 60, cost 38, floor 30. 10 h left: floor is cost 38 -> 30% (Rs 42) ok, 40% (Rs 36) blocked.
    assert maths.allowed_arms(60, 38, 30, 10.0, 0.5, 6) == [0.0, 0.1, 0.2, 0.3]
    # within 6 h below cost is allowed down to floor 30 (50% = Rs 30).
    assert maths.allowed_arms(60, 38, 30, 6.0, 0.5, 6) == [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    assert maths.allowed_arms(60, 38, 30, 5.0, 0.3, 6) == [0.0, 0.1, 0.2, 0.3]  # max_cut caps it


def regret_row(batch_id, actual, rec):
    from app.db import BatchRegret
    arm, best = maths.best_arm(rec)
    return BatchRegret(learning_on=True, sim_day=1, batch_id=batch_id, category="dairy", bucket="6-12",
                       actual=actual, best=best, best_arm=arm, regret=best - actual,
                       recovery_by_arm={str(a): v for a, v in rec.items()})


def test_candidates_use_best_allowed_arm():
    from app.nightly import lesson_candidates
    rec = {0.0: 700, 0.1: 918, 0.2: 980, 0.3: 1040, 0.4: 1080, 0.5: 1000}  # 40% is best but blocked
    c = lesson_candidates([regret_row("B11", 918, rec)], {"B11": [0.0, 0.1, 0.2, 0.3]})
    assert len(c) == 1 and c[0]["best_arm"] == 0.3 and c[0]["best"] == 1040 and c[0]["regret"] == 122
    assert set(c[0]["recovery_by_arm"]) == {"0.0", "0.1", "0.2", "0.3"}


def test_no_candidate_when_only_a_blocked_arm_beats_actual():
    from app.nightly import lesson_candidates
    rec = {0.0: 700, 0.1: 918, 0.2: 900, 0.3: 850, 0.4: 1080, 0.5: 1000}
    assert lesson_candidates([regret_row("B11", 918, rec)], {"B11": [0.0, 0.1, 0.2, 0.3]}) == []
    assert lesson_candidates([regret_row("B11", 800, rec)], {}) == []  # inventory unknown: no lesson


def test_critic_drops_a_blocked_suggestion():
    batches = [{"batch_id": "B11", "allowed_discounts": [0.0, 0.1, 0.2, 0.3]}]
    drafts = [critic.LessonDraft(batch_id="B11", advice="When x, cut 40%", evidence="B11: 1080 vs 918",
                                 suggested_discount=0.4, category="dairy"),
              critic.LessonDraft(batch_id="B11", advice="When x, cut 30%", evidence="B11: 1040 vs 918",
                                 suggested_discount=0.3, category="dairy")]
    assert [d.suggested_discount for d in critic._clean(drafts, batches)] == [0.3]


async def test_curator_corroborates_only_lessons_from_earlier_nights(monkeypatch):
    from app import nightly
    calls, created = [], []

    async def embed(_):
        return [0.0]

    async def nearest(vec, category):
        same = {"situation": "s", "suggested_discount": 0.1, "similarity": 0.95}
        return [{"lesson_id": "OLD", **same}] if category == "dairy" else [{"lesson_id": i, **same} for i in created]

    async def add_evidence(lid, evidence, corroborated=False):
        calls.append((lid, corroborated))

    async def create_lesson(body, vec):
        created.append("NEW")
        return type("V", (), {"lesson_id": "NEW"})()
    monkeypatch.setattr(nightly, "embed", embed)
    for name, fn in (("nearest", nearest), ("add_evidence", add_evidence), ("create_lesson", create_lesson)):
        monkeypatch.setattr(nightly.memory, name, fn)
    d = lambda bid, cat: critic.LessonDraft(batch_id=bid, advice="When x, y", evidence="e",  # noqa: E731
                                            suggested_discount=0.1, category=cat)
    res = await nightly.curate([d("A", "dairy"), d("B", "bakery"), d("C", "bakery")],
                               {"A": "s", "B": "s", "C": "s"})
    assert res == {"created": ["NEW"], "merged": ["OLD", "NEW"]}
    assert calls == [("OLD", True), ("NEW", False)]  # an earlier night's lesson vs one created tonight


def test_the_category_comes_from_the_batch_not_the_model():
    draft = critic.LessonDraft(batch_id="A", advice="x", evidence="e", suggested_discount=0.2, category="Pricing Strategy")
    assert [d.category for d in critic._clean([draft], [{"batch_id": "A", "category": "dairy"}])] == ["dairy"]


def test_replay_confirms_a_candidate_the_model_did_not_repeat():
    from app.nightly import confirmations
    b = {"batch_id": "A", "situation": "s", "category": "dairy", "bucket": "6-12", "sim_day": 2, "actions": [],
         "actual": 700, "best": 1040, "best_arm": 0.3, "regret": 340}
    old = {"situation": "s", "suggested_discount": 0.3, "status": "candidate"}
    [d] = confirmations([b], [], [old])
    assert (d.batch_id, d.suggested_discount) == ("A", 0.3)
    assert confirmations([b], [d], [old]) == []  # the critic repeated it itself
    for other in ({"status": "active"}, {"suggested_discount": 0.2}, {"situation": "t"}):
        assert confirmations([b], [], [old | other]) == []


async def test_failed_embeddings_cost_the_lessons_not_the_night(monkeypatch):
    from app import nightly

    async def refused(_):
        raise RuntimeError("401")
    monkeypatch.setattr(nightly, "embed", refused)
    d = critic.LessonDraft(batch_id="A", advice="x", evidence="e", suggested_discount=0.2, category="dairy")
    assert await nightly.curate([d], {"A": "s"}) == {"created": [], "merged": [], "error": "RuntimeError"}


def test_only_the_same_situation_and_discount_is_the_same_lesson():
    from app.nightly import same_lesson
    rain, clear = "dairy | 6-12h to expiry | rain", "dairy | 6-12h to expiry | clear"
    draft = critic.LessonDraft(batch_id="A", advice="x", evidence="e", suggested_discount=0.2, category="dairy")
    hit = {"lesson_id": "L", "similarity": 1.0, "situation": rain, "suggested_discount": 0.2}
    assert same_lesson([hit | {"suggested_discount": 0.4}, hit], draft, rain) == hit
    assert same_lesson([hit | {"similarity": 0.903}], draft, clear) is None  # measured with real embeddings
    assert same_lesson([], draft, rain) is None


# --- replay-best posteriors ---

def test_replay_best_deltas_credit_best_and_charge_the_arm_used():
    d = maths.replay_best_deltas([("dairy", "6-12", 0.0, 0.3), ("dairy", "6-12", 0.3, 0.3), ("bakery", "0-6", None, 0.2)])
    assert d == {"dairy:6-12:30": (4.0, 0.0), "dairy:6-12:0": (0.0, 2.0), "bakery:0-6:20": (2.0, 0.0)}


def test_credit_arms_and_items():
    from app.db import Outcome
    from app.nightly import credit_arms, replay_items
    rec = {0.0: 700, 0.1: 918, 0.2: 980, 0.3: 1040, 0.4: 1080, 0.5: 1000}
    rows = [regret_row("BETTER", 918, rec), regret_row("BEST", 1080, rec), regret_row("UNKNOWN", 700, rec),
            regret_row("BLOCKED", 1050, rec)]
    allowed = {"BETTER": [0.0, 0.1, 0.2, 0.3], "BLOCKED": [0.0, 0.1, 0.2, 0.3]}
    credit = credit_arms(rows, allowed)
    # BEST: no regret -> what was done is credited (missing). BLOCKED: only the blocked 40% beat it -> missing too.
    assert credit == {"BETTER": 0.3, "UNKNOWN": None}

    def out(bid, actions, hours=10.0):
        return Outcome(learning_on=True, sim_day=1, batch_id=bid, category="dairy", hours_to_expiry=hours,
                       bucket="6-12", revenue=0, units_sold=0, units_wasted=0, actions=actions)
    shelf = {"agent": "shelf_price", "discount": 0.1, "hours_to_expiry": 4.0}
    bundle = {"agent": "bundle", "discount": 0.0968, "hours_to_expiry": 3.0}
    items = replay_items([out("BETTER", [shelf, bundle]), out("BEST", []), out("UNKNOWN", [shelf])], credit)
    # last shelf markdown sets the arm used and the bucket; a bundle's discount is not an arm; UNKNOWN skipped
    assert items == [("dairy", "0-6", 0.1, 0.3)]


def test_lesson_verdict_within_tolerance_of_best_allowed():
    rec = {0.0: 700, 0.1: 918, 0.2: 990, 0.3: 1040, 0.4: 1080}
    allowed = [0.0, 0.1, 0.2, 0.3]
    assert maths.lesson_verdict(0.3, rec, allowed) is True     # the best allowed (40% is blocked)
    assert maths.lesson_verdict(0.2, rec, allowed) is True     # 990 >= 1040 x 0.95
    assert maths.lesson_verdict(0.1, rec, allowed) is False
    assert maths.lesson_verdict(0.5, rec, allowed) is None     # no replay for that arm


def test_apply_deltas_decays_old_evidence_first():
    new = maths.apply_deltas({"k": Beta(alpha=11, beta=3)}, {"k": (2.0, 0.0), "fresh": (0.0, 2.0)}, gamma=0.5)
    assert new["k"] == Beta(alpha=8, beta=2)          # 1 + .5*10 + 2, 1 + .5*2
    assert new["fresh"] == Beta(alpha=1, beta=3)      # unknown keys start at the prior
    assert maths.apply_deltas({"k": Beta(alpha=11, beta=3)}, {"k": (2.0, 0.0)})["k"] == Beta(alpha=13, beta=3)


def _md(hour, hours_left, discount=0.3, agent="shelf_price"):
    return {"agent": agent, "discount": discount, "sim_hour": hour, "hours_to_expiry": hours_left}


def test_replay_from_hour_is_the_hour_after_the_last_same_day_markdown():
    from datetime import datetime
    exp = datetime(2026, 1, 2, 8, tzinfo=UTC)                       # day 2, hour 8
    assert maths.replay_from_hour(2, [_md(15, 17), _md(18, 14)], datetime(2026, 1, 3, 8, tzinfo=UTC),
                                  22) == 19                                 # day 2 18:00 is 14 h before day 3 08:00
    assert maths.replay_from_hour(1, [_md(14, 18), _md(18, 14)], exp, 22) == 19
    assert maths.replay_from_hour(2, [_md(18, 14)], exp, 22) is None        # that markdown was on day 1
    assert maths.replay_from_hour(1, [_md(14, 18), _md(21, 11)], exp, 22) == 15   # 21:00 never reached shoppers
    assert maths.replay_from_hour(1, [_md(14, 18, agent="bundle")], exp, 22) is None
    assert maths.replay_from_hour(1, [], exp, 22) is None


def test_sell_through_deltas_are_shares_of_the_units_left_by_arm():
    d = maths.sell_through_deltas([("dairy", "6-12", 40, {0.0: 20, 0.5: 40})])
    assert d["st:dairy:6-12:0"] == (pytest.approx(1.0), pytest.approx(1.0))   # half sold, step 2
    assert d["st:dairy:6-12:50"] == (pytest.approx(2.0), pytest.approx(0.0))
    assert maths.sell_through_deltas([("dairy", "6-12", 0, {0.0: 0})]) == {}


def test_units_sold_before_the_markdown_do_not_count_for_the_arm():
    # 40 units at Rs 60: 20 sell at full price, then a 50% markdown at 18:00 sells none. Replay still says Rs 1200.
    before = [(10, 12, 60.0, "shelf"), (17, 8, 60.0, "shelf")]
    left, sold = maths.shelf_units_by_arm(40, 60.0, {0.5: 1200.0, 0.3: 1200.0 + 5 * 42.0}, before, from_hour=18)
    assert (left, sold) == (20, {0.5: 0, 0.3: 5})
    d = maths.sell_through_deltas([("dairy", "6-12", left, sold)])
    assert d["st:dairy:6-12:50"] == (pytest.approx(0.0), pytest.approx(2.0))


def test_earlier_sales_below_the_arm_price_do_not_lower_its_share():
    # 20 sold at Rs 30 in the morning; at full price the 20 left all sell. The old share was 1800 / 2400.
    assert maths.shelf_units_by_arm(40, 60.0, {0.0: 600.0 + 1200.0}, [(9, 20, 30.0, "shelf")], 12) == (20, {0.0: 20})


def test_offer_and_cafe_sales_do_not_count_as_shelf_sales():
    # Before 12:00 a café takes 10 at Rs 40; after it members take 4 at Rs 45 while the shelf sells 6 at Rs 48.
    real = [(10, 10, 40.0, "b2b"), (14, 6, 48.0, "shelf"), (15, 4, 45.0, "offer")]
    assert maths.shelf_units_by_arm(40, 60.0, {0.2: 400 + 180 + 6 * 48.0}, real, 12) == (30, {0.2: 6})


def test_offers_that_replay_dropped_because_the_shelf_sold_out():
    # 10 left at 12:00 and 4 offer units at Rs 45. At 50% off the shelf takes 9 first, so replay keeps 1 offer unit.
    real = [(9, 30, 60.0, "shelf"), (13, 1, 45.0, "offer"), (15, 3, 45.0, "offer")]
    assert maths.shelf_units_by_arm(40, 60.0, {0.5: 1800 + 45 + 9 * 30.0}, real, 12) == (10, {0.5: 9})


def test_replay_figures_that_fit_no_whole_units_teach_nothing():
    assert maths.shelf_units_by_arm(40, 60.0, {0.0: 1234.5}, [], None) == (40, {})
    assert maths.shelf_units_by_arm(20, 60.0, {0.0: 1200.0}, [(9, 20, 60.0, "shelf")], 12) == (0, {})  # none left


def test_sale_event_keys_give_day_and_hour():
    from app.clients.sales import parse_key
    assert parse_key("day-3:B-PASTA-001:shelf:10") == (3, 10)
    assert parse_key("day-2:B-SPINACH-001:offer:d2h18-B-SPINACH-001-37423c4c63-o:45") == (2, 21)
