"""Pure learning maths (starting values from the brief)."""
from collections import defaultdict

from dsd_contracts import ARMS, Beta, expiry_bucket, posterior_key

POSTERIOR_STEP = 2.0  # was 5 (brief): one unusual night swung the bandit too hard
FEEDBACK_TOLERANCE = 0.05  # a cited arm within 5% of the best allowed replayed recovery counts as a success
TOP_REGRET_BATCHES = 3
MAX_LESSONS = 3
DEDUP_SIMILARITY = 0.90


def best_arm(recovery_by_arm: dict[float, float]) -> tuple[float, float]:
    """Highest recovery; ties go to the smaller cut."""
    arm = max(sorted(recovery_by_arm), key=lambda a: recovery_by_arm[a])
    return arm, recovery_by_arm[arm]


def sold_ratio(units_sold: float, units_wasted: float) -> float | None:
    total = units_sold + units_wasted
    return None if total <= 0 else units_sold / total


def posterior_deltas(outcomes: list[dict]) -> dict[str, tuple[float, float]]:
    """outcomes: [{units_sold, units_wasted, actions: [ActionRecord dicts]}] -> {key: (d_alpha, d_beta)}."""
    deltas: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for o in outcomes:
        sold = sold_ratio(o["units_sold"], o["units_wasted"])
        if sold is None:
            continue
        for a in o["actions"]:
            if a.get("discount") is None:
                continue
            key = posterior_key(a["category"], expiry_bucket(a["hours_to_expiry"]), a["discount"])
            deltas[key][0] += POSTERIOR_STEP * sold
            deltas[key][1] += POSTERIOR_STEP * (1 - sold)
    return {k: (v[0], v[1]) for k, v in deltas.items()}


def replay_best_deltas(items: list[tuple[str, str, float | None, float]]) -> dict[str, tuple[float, float]]:
    """items: (category, bucket, arm used or None, arm to credit). The credited arm gets alpha += POSTERIOR_STEP;
    the arm used, when it is another one, gets beta += POSTERIOR_STEP. Rewards follow replayed revenue, not
    sell-through (which always favours deeper cuts)."""
    deltas: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for category, bucket, used, credit in items:
        deltas[posterior_key(category, bucket, credit)][0] += POSTERIOR_STEP
        if used is not None and abs(used - credit) > 1e-9:
            deltas[posterior_key(category, bucket, used)][1] += POSTERIOR_STEP
    return {k: (v[0], v[1]) for k, v in deltas.items()}


def lesson_verdict(arm: float, recovery_by_arm: dict[float, float], allowed: list[float]) -> bool | None:
    """Did the arm a lesson led to earn (nearly) as much as the best allowed arm, by replay? None: unknown."""
    found = best_allowed(recovery_by_arm, allowed)
    got = next((v for a, v in recovery_by_arm.items() if abs(a - arm) <= 1e-9), None)
    if found is None or got is None:
        return None
    return got >= found[1] * (1 - FEEDBACK_TOLERANCE)


SELL_THROUGH_PREFIX = "st:"  # memory keys "st:dairy:6-12:30": share of a batch that sells at that arm, by replay


def sell_through_key(category: str, bucket: str, arm: float) -> str:
    return SELL_THROUGH_PREFIX + posterior_key(category, bucket, arm)


def sell_through_deltas(items: list[tuple[str, str, int, float, dict[float, float]]]) -> dict[str, tuple[float, float]]:
    """items: (category, bucket, units, list_price, {arm: replayed recovery}). Each arm's share of the batch that
    would have sold, recovery / (units x list_price x (1 - arm)), capped to [0, 1], adds POSTERIOR_STEP x share to
    alpha and the rest to beta. Unlike the replay_best posteriors (how often an arm was best), these are rupee
    forecasts: expected recovery = mean x units x price."""
    deltas: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for category, bucket, units, list_price, rec in items:
        if units <= 0 or list_price <= 0:
            continue
        for arm, recovery in rec.items():
            share = min(max(recovery / (units * list_price * (1 - arm)), 0.0), 1.0)
            d = deltas[sell_through_key(category, bucket, arm)]
            d[0] += POSTERIOR_STEP * share
            d[1] += POSTERIOR_STEP * (1 - share)
    return {k: (a, b) for k, (a, b) in deltas.items()}


def decay(value: float, gamma: float) -> float:
    """Shrink the evidence above the Beta(1, 1) prior: 1 + gamma * (value - 1)."""
    return 1.0 + gamma * (value - 1.0)


def replay_from_hour(sim_day: int, actions: list[dict], expires_at, close_hour: int) -> int | None:
    """D45 from_hour for a batch: the hour after its last shelf-price markdown made on sim_day (a label set at hour h
    reaches shoppers at h + 1). None, i.e. replay from opening, when no markdown on that day took effect: the day
    started at a price chosen earlier. A markdown's day comes from its hours_to_expiry and the batch's expiry."""
    from dsd_contracts import hours_to_expiry
    hours = [a["sim_hour"] + 1 for a in actions
             if a.get("agent") == "shelf_price" and snap_arm(a.get("discount")) is not None
             and a.get("sim_hour") is not None and a["sim_hour"] + 1 < close_hour
             and abs(hours_to_expiry(expires_at, sim_day, a["sim_hour"]) - a["hours_to_expiry"]) < 0.5]
    return max(hours) if hours else None


def apply_deltas(current: dict[str, Beta], deltas: dict[str, tuple[float, float]],
                 gamma: float = 1.0) -> dict[str, Beta]:
    """Old evidence fades by gamma before tonight's is added, so later days outweigh early ones."""
    out = {}
    for k, (da, db) in deltas.items():
        b = current.get(k, Beta())
        out[k] = Beta(alpha=decay(b.alpha, gamma) + da, beta=decay(b.beta, gamma) + db)
    return out


def snap_arm(discount: float | None) -> float | None:
    """A critic's suggestion must be one of ARMS; anything else becomes None."""
    if discount is None:
        return None
    return next((a for a in ARMS if abs(a - discount) <= 1e-9), None)


def effective_floor(unit_cost: float, floor_price: float, hours_left: float, below_cost_within_hours: float) -> float:
    """The orchestrator's rule (services/orchestrator/app/guardrails.py): below cost only near expiry."""
    return floor_price if hours_left <= below_cost_within_hours else max(unit_cost, floor_price)


def allowed_arms(list_price: float, unit_cost: float, floor_price: float, hours_left: float,
                 max_cut: float, below_cost_within_hours: float) -> list[float]:
    """The ARMS the guardrails would let through for this batch at that time, smallest cut first."""
    floor = effective_floor(unit_cost, floor_price, hours_left, below_cost_within_hours)
    return [a for a in ARMS if a <= max_cut + 1e-9 and list_price * (1 - a) >= floor - 1e-9]


def best_allowed(recovery_by_arm: dict[float, float], allowed: list[float]) -> tuple[float, float] | None:
    """best_arm over the allowed arms only; None when no arm is allowed."""
    rec = {a: v for a, v in recovery_by_arm.items() if any(abs(a - x) <= 1e-9 for x in allowed)}
    return best_arm(rec) if rec else None
