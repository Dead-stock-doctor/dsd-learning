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
    assert d == {"dairy:6-12:20": (pytest.approx(3.75), pytest.approx(1.25)),
                 "dairy:0-6:30": (pytest.approx(3.75), pytest.approx(1.25))}
    new = maths.apply_deltas({"dairy:6-12:20": Beta(alpha=2, beta=2)}, d)
    assert new["dairy:6-12:20"] == Beta(alpha=5.75, beta=3.25) and new["dairy:0-6:30"] == Beta(alpha=4.75, beta=2.25)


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
