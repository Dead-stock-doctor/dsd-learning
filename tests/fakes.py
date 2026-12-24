"""In-memory fakes for memory-service (C), simulator and inventory (A), served through respx."""
import json
import math
import re
import uuid

import httpx

PRICE, UNITS, COST = 60.0, 40, 38.0


def demand(arm: float) -> float:
    """Share of the batch sold at this discount; revenue peaks at 0.3."""
    return min(1.0, 0.3 + arm * 2)


def recovery(arm: float) -> float:
    return round(PRICE * (1 - arm) * UNITS * demand(arm), 2)


class FakeMemory:
    def __init__(self):
        self.lessons: dict[str, dict] = {}
        self.posteriors: dict[str, dict] = {}
        self.feedback: list[tuple[str, bool]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        m, path = request.method, request.url.path
        body = json.loads(request.content) if request.content else None
        public = lambda lsn: {k: v for k, v in lsn.items() if k != "embedding"}  # noqa: E731
        if m == "GET" and path == "/lessons":
            return httpx.Response(200, json=[public(x) for x in self.lessons.values()])
        if m == "POST" and path == "/lessons/nearest":
            def sim(x):
                a, b = x["embedding"], body["embedding"]
                return sum(p * q for p, q in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))
            cands = [x for x in self.lessons.values() if not body.get("category")
                     or x["category"] in (body["category"], None)]
            cands.sort(key=sim, reverse=True)
            return httpx.Response(200, json=[{**public(x), "similarity": sim(x)} for x in cands[:body["k"]]])
        if m == "POST" and path == "/lessons":
            lid = str(uuid.uuid4())
            self.lessons[lid] = {**body, "lesson_id": lid, "alpha": 1.0, "beta": 1.0, "status": "candidate",
                                 "times_used": 0}
            return httpx.Response(201, json=public(self.lessons[lid]))
        if mm := re.fullmatch(r"/lessons/([^/]+)/evidence", path):
            self.lessons[mm[1]]["evidence"] += "\n" + body["evidence"]
            return httpx.Response(200, json=public(self.lessons[mm[1]]))
        if mm := re.fullmatch(r"/lessons/([^/]+)/feedback", path):
            if mm[1] not in self.lessons:
                return httpx.Response(404)
            self.feedback.append((mm[1], body["success"]))
            return httpx.Response(200, json=public(self.lessons[mm[1]]))
        if path == "/posteriors" and m == "GET":
            keys = request.url.params.get_list("keys")
            return httpx.Response(200, json={k: v for k, v in self.posteriors.items() if k in keys})
        if path == "/posteriors" and m == "PUT":
            self.posteriors.update(body)
            return httpx.Response(200, json=body)
        return httpx.Response(404)


class FakeSimulator:
    def __init__(self):
        self.replays = 0
        self.from_hours: dict[str, int | None] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/replay":
            self.replays += 1
            body = json.loads(request.content)
            self.from_hours |= {a["batch_id"]: a.get("from_hour") for a in body["actions"]}
            return httpx.Response(200, json={"batches": [{"batch_id": a["batch_id"], "recovery": recovery(a["discount"])}
                                                         for a in body["actions"]]})
        if mm := re.fullmatch(r"/day/(\d+)/context", request.url.path):
            return httpx.Response(200, json={"sim_day": int(mm[1]), "hour": 18, "weather": "rain", "event": None,
                                             "is_payday": False})
        return httpx.Response(404)


def fake_inventory(request: httpx.Request) -> httpx.Response:
    bid = request.url.path.rsplit("/", 1)[-1]
    return httpx.Response(200, json={
        "batch_id": bid, "sku": "MILK-1L", "name": "Toned milk 1 L", "category": "dairy", "units": 0,
        "unit_cost": COST, "list_price": PRICE, "price": PRICE, "floor_price": 30.0,
        "expires_at": "2026-01-02T08:00:00Z", "hours_to_expiry": 0.0, "status": "expired"})
