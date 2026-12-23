"""A tiny deterministic store world for dev and the experiment while A's simulator is not ready.

Batches for (seed, day) are generated deterministically and their ids encode seed/day/index, so the fake
services are stateless. True demand: sell-through = base + slope x discount (capped at 1); the best discount
depends on the expiry bucket (0-6h: 0.4, 6-12h: 0.3, 12-24h: 0.2, 24h+: 0).
"""
import hashlib

import numpy as np

from dsd_contracts import api as A
from dsd_contracts import expiry_bucket, sim_time

CATALOG = [  # sku, name, category, list_price, unit_cost
    ("MILK-1L", "Toned milk 1 L", "dairy", 60.0, 38.0),
    ("CURD-400", "Curd 400 g", "dairy", 45.0, 28.0),
    ("BREAD-WHT", "White bread 400 g", "bakery", 45.0, 25.0),
    ("BUNS-6", "Pav buns (6)", "bakery", 35.0, 18.0),
    ("SPINACH", "Spinach bunch", "produce", 30.0, 15.0),
    ("TOMATO-1K", "Tomatoes 1 kg", "produce", 40.0, 22.0),
]
PANTRY = [("OATS-500", "Rolled oats 500 g", "pantry", 120.0), ("PASTA-500", "Pasta 500 g", "pantry", 95.0)]
DEMAND = {"0-6": (0.15, 2.0), "6-12": (0.40, 1.2), "12-24": (0.55, 1.0), "24+": (0.80, 0.6)}
CATEGORY_LIFT = {"dairy": 0.0, "bakery": 0.03, "produce": -0.03}
HOURS = [3.0, 5.0, 8.0, 10.0, 16.0, 20.0, 30.0, 40.0]
BATCHES_PER_DAY = 12
CHECK_HOUR = 18
WEATHER = ["clear", "rain", "hot", "clear", "cloudy"]


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big"))


def batch_id(seed: int, day: int, i: int) -> str:
    return f"S{seed}-D{day}-B{i:02d}"


def parse_batch_id(bid: str) -> tuple[int, int, int]:
    s, d, b = bid.split("-")
    return int(s[1:]), int(d[1:]), int(b[1:])


def context(seed: int, day: int) -> dict:
    r = _rng(seed, day, "ctx")
    return {"sim_day": day, "hour": CHECK_HOUR, "weather": WEATHER[int(r.integers(len(WEATHER)))], "event": None,
            "is_payday": day % 7 == 1}


def make_batch(seed: int, day: int, i: int) -> dict:
    r = _rng(seed, day, i)
    sku, name, cat, list_price, cost = CATALOG[int(r.integers(len(CATALOG)))]
    h = HOURS[int(r.integers(len(HOURS)))]
    expires = sim_time(day, CHECK_HOUR + h)
    return {"batch_id": batch_id(seed, day, i), "sku": sku, "name": name, "category": cat,
            "units": int(r.integers(20, 61)), "unit_cost": cost, "list_price": list_price, "price": list_price,
            "floor_price": round(cost * 0.6, 2), "expires_at": expires.isoformat(), "hours_to_expiry": h}


def batches(seed: int, day: int) -> list[dict]:
    return [make_batch(seed, day, i) for i in range(BATCHES_PER_DAY)]


def batch_record(bid: str) -> dict:
    s, d, i = parse_batch_id(bid)
    return A.BatchRecord(**make_batch(s, d, i), status="active").model_dump(mode="json")


def sell_through(b: dict, discount: float) -> float:
    base, slope = DEMAND[expiry_bucket(b["hours_to_expiry"])]
    noise = _rng(b["batch_id"], "noise").normal(0, 0.04)  # same noise for every arm: a fair replay
    return float(np.clip(base + CATEGORY_LIFT[b["category"]] + slope * discount + noise, 0, 1))


def outcome(b: dict, discount: float) -> tuple[float, int, int]:
    """(revenue, units_sold, units_wasted) if the whole batch sells at this discount off list price."""
    sold = int(round(b["units"] * sell_through(b, discount)))
    return round(round(b["list_price"] * (1 - discount), 2) * sold, 2), sold, b["units"] - sold


def stock(seed: int, day: int) -> list[dict]:
    items: dict[str, dict] = {}
    for b in batches(seed, day):
        it = items.setdefault(b["sku"], {"sku": b["sku"], "name": b["name"], "category": b["category"], "units": 0,
                                         "price": b["list_price"]})
        it["units"] += b["units"]
    return list(items.values()) + [{"sku": s, "name": n, "category": c, "units": 25, "price": p}
                                   for s, n, c, p in PANTRY]
