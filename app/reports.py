"""Daily money report (D66): pure sums over finished batches, so they can be checked by hand."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from dsd_contracts import api as A


@dataclass(frozen=True)
class Facts:
    """What a batch cost and listed at; the same in both learning modes, because the seed delivers the same batches."""
    unit_cost: float
    list_price: float


def _r(x: float) -> float:
    return round(x + 0.0, 2)


def daily(outcomes: Iterable, regrets: Iterable, facts: Mapping[str, Facts]) -> list[A.DailyReport]:
    """outcomes: rows with learning_on, sim_day, batch_id, revenue, units_sold, units_wasted and (D68) total_revenue,
    total_units_sold: the batch's sales over its whole life, which the money figures use. A row without them (recorded
    before D68) counts only its last day's sales, and its day says `full_sales: false`.
    regrets: rows with learning_on, sim_day, batch_id, recovery_by_arm ({"0.0": rupees, ...}). The replay covers the
    last day only, so recovered revenue compares the last day's sales with it.
    A batch whose cost is unknown is left out rather than counted at zero."""
    baseline = {(r.learning_on, r.sim_day, r.batch_id): float(r.recovery_by_arm["0.0"])
                for r in regrets if "0.0" in r.recovery_by_arm}
    days: dict[tuple[bool, int], dict] = {}
    for o in outcomes:
        f = facts.get(o.batch_id)
        if f is None:
            continue
        d = days.setdefault((o.learning_on, o.sim_day), {"batches": 0, "revenue": 0.0, "cogs": 0.0, "at_list": 0.0,
                                                          "sold": 0, "wasted": 0, "waste": 0.0, "base": 0.0,
                                                          "replayed": True, "last_day": 0.0, "full": True})
        whole = getattr(o, "total_revenue", None) is not None and getattr(o, "total_units_sold", None) is not None
        revenue = o.total_revenue if whole else o.revenue
        sold = o.total_units_sold if whole else o.units_sold
        d["full"] &= whole
        d["batches"] += 1
        d["revenue"] += revenue
        d["last_day"] += o.revenue
        d["cogs"] += sold * f.unit_cost
        d["at_list"] += sold * f.list_price
        d["sold"] += sold
        d["wasted"] += o.units_wasted
        d["waste"] += o.units_wasted * f.unit_cost
        b = baseline.get((o.learning_on, o.sim_day, o.batch_id))
        if b is None:
            d["replayed"] = False
        else:
            d["base"] += b
    out = []
    for (on, day), d in sorted(days.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        base = _r(d["base"]) if d["replayed"] else None
        out.append(A.DailyReport(
            sim_day=day, learning_on=on, batches=d["batches"], revenue=_r(d["revenue"]), cost_of_goods=_r(d["cogs"]),
            gross_margin=_r(d["revenue"] - d["cogs"]), markdown_spend=_r(d["at_list"] - d["revenue"]),
            units_sold=d["sold"], units_wasted=d["wasted"], waste_value=_r(d["waste"]), baseline_revenue=base,
            recovered_vs_baseline=_r(d["last_day"] - d["base"]) if d["replayed"] else None, full_sales=d["full"]))
    return out
