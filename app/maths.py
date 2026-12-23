"""Pure learning maths (starting values from the brief)."""
from collections import defaultdict

from dsd_contracts import ARMS, Beta, expiry_bucket, posterior_key

POSTERIOR_STEP = 5.0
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


def apply_deltas(current: dict[str, Beta], deltas: dict[str, tuple[float, float]]) -> dict[str, Beta]:
    out = {}
    for k, (da, db) in deltas.items():
        b = current.get(k, Beta())
        out[k] = Beta(alpha=b.alpha + da, beta=b.beta + db)
    return out


def snap_arm(discount: float | None) -> float | None:
    """A critic's suggestion must be one of ARMS; anything else becomes None."""
    if discount is None:
        return None
    return next((a for a in ARMS if abs(a - discount) <= 1e-9), None)
