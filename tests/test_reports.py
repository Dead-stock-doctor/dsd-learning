"""D66/D68: the daily report's maths against numbers worked out by hand."""
from types import SimpleNamespace as Row

from app.reports import Facts, daily

FACTS = {"MILK": Facts(unit_cost=38.0, list_price=60.0), "BREAD": Facts(unit_cost=20.0, list_price=45.0)}


def outcome(on, day, batch, revenue, sold, wasted, total_revenue=None, total_sold=None):
    """Without totals: a row recorded before D68, whose last day's sales are all that is known."""
    return Row(learning_on=on, sim_day=day, batch_id=batch, revenue=revenue, units_sold=sold, units_wasted=wasted,
               total_revenue=total_revenue, total_units_sold=total_sold)


def regret(on, day, batch, at_zero):
    return Row(learning_on=on, sim_day=day, batch_id=batch, recovery_by_arm={"0.0": at_zero, "0.3": 1.0})


def test_one_day_by_hand():
    # MILK: 50 sold for Rs 2400, 10 wasted; no markdown would have earned Rs 2100.
    #   cost 50 x 38 = 1900, margin 2400 - 1900 = 500, markdown 50 x 60 - 2400 = 600, waste 10 x 38 = 380
    # BREAD: 30 sold for Rs 1215 (Rs 40.50 each), none wasted; no markdown: Rs 1350.
    #   cost 30 x 20 = 600, margin 1215 - 600 = 615, markdown 30 x 45 - 1215 = 135, waste 0
    # Day: revenue 3615, cost 2500, margin 1115, markdown 735, 80 sold, 10 wasted, waste 380,
    #   baseline 2100 + 1350 = 3450, recovered 3615 - 3450 = 165
    [day] = daily([outcome(True, 3, "MILK", 2400.0, 50, 10), outcome(True, 3, "BREAD", 1215.0, 30, 0)],
                  [regret(True, 3, "MILK", 2100.0), regret(True, 3, "BREAD", 1350.0)], FACTS)
    assert day.model_dump() == {
        "sim_day": 3, "learning_on": True, "batches": 2, "revenue": 3615.0, "cost_of_goods": 2500.0,
        "gross_margin": 1115.0, "markdown_spend": 735.0, "units_sold": 80, "units_wasted": 10, "waste_value": 380.0,
        "baseline_revenue": 3450.0, "recovered_vs_baseline": 165.0, "full_sales": False}


def test_learning_on_and_off_stay_apart_and_come_out_day_by_day():
    # Off, day 3: MILK 45 sold for Rs 2100, 15 wasted, baseline Rs 2100.
    #   cost 1710, margin 390, markdown 2700 - 2100 = 600, waste 570, recovered 0
    rows = daily([outcome(True, 3, "MILK", 2400.0, 50, 10), outcome(False, 3, "MILK", 2100.0, 45, 15),
                  outcome(True, 2, "BREAD", 1215.0, 30, 0)],
                 [regret(True, 3, "MILK", 2100.0), regret(False, 3, "MILK", 2100.0), regret(True, 2, "BREAD", 1350.0)],
                 FACTS)
    assert [(r.sim_day, r.learning_on) for r in rows] == [(2, True), (3, False), (3, True)]
    off = rows[1]
    assert (off.cost_of_goods, off.gross_margin, off.markdown_spend, off.waste_value, off.recovered_vs_baseline) == (
        1710.0, 390.0, 600.0, 570.0, 0.0)
    assert rows[2].gross_margin == 500.0  # the on run's milk alone


def test_a_day_without_a_replay_has_no_baseline_and_an_unknown_batch_is_left_out():
    [day] = daily([outcome(True, 1, "MILK", 2400.0, 50, 10), outcome(True, 1, "GHOST", 999.0, 9, 9)], [], FACTS)
    assert (day.batches, day.revenue, day.baseline_revenue, day.recovered_vs_baseline) == (1, 2400.0, None, None)


def test_a_day_where_markdowns_lost_money_shows_a_negative_recovery():
    # MILK sold out at a deep cut: Rs 1800 against Rs 2100 with no markdown -> recovered -300
    [day] = daily([outcome(True, 4, "MILK", 1800.0, 50, 0)], [regret(True, 4, "MILK", 2100.0)], FACTS)
    assert (day.markdown_spend, day.recovered_vs_baseline) == (1200.0, -300.0)


def test_money_counts_the_whole_life_of_a_batch_and_recovery_only_its_last_day():
    """D68. MILK sold 20 for Rs 1200 (at list) on day 2, then 30 for Rs 1200 on day 3, its last day; 10 wasted.
    Whole life: 50 sold for Rs 2400, cost 50 x 38 = 1900, margin 500, markdown 50 x 60 - 2400 = 600, waste 380.
    The replay covers day 3: no markdown would have earned Rs 1000 that day, so recovered = 1200 - 1000 = 200."""
    [day] = daily([outcome(True, 3, "MILK", 1200.0, 30, 10, total_revenue=2400.0, total_sold=50)],
                  [regret(True, 3, "MILK", 1000.0)], FACTS)
    assert (day.revenue, day.units_sold, day.cost_of_goods, day.gross_margin, day.markdown_spend, day.waste_value,
            day.baseline_revenue, day.recovered_vs_baseline, day.full_sales) == (
        2400.0, 50, 1900.0, 500.0, 600.0, 380.0, 1000.0, 200.0, True)


def test_one_row_without_totals_marks_the_day_as_not_full():
    rows = daily([outcome(True, 3, "MILK", 1200.0, 30, 10, total_revenue=2400.0, total_sold=50),
                  outcome(True, 3, "BREAD", 450.0, 10, 0)], [], FACTS)
    assert rows[0].revenue == 2850.0 and rows[0].units_sold == 60 and rows[0].full_sales is False
