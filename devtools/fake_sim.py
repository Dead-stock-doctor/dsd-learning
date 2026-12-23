"""Fake simulator + inventory (dev only), speaking the dsd_contracts.api bodies.

uv run uvicorn devtools.fake_sim:app --port 8004   (serve it on 8002 too for inventory)
"""
from fastapi import FastAPI

from dsd_contracts import DayContext
from dsd_contracts import api as A

from . import world

app = FastAPI(title="fake simulator + inventory (dev)")
SEED_OF_DAY: dict[int, int] = {}


@app.get("/health")
async def health() -> dict:
    return {"service": "fake_sim", "status": "ok"}


@app.post("/replay", response_model=A.ReplayResponse)
async def replay(body: A.ReplayRequest) -> A.ReplayResponse:
    return A.ReplayResponse(batches=[
        A.ReplayBatch(batch_id=a.batch_id, recovery=world.outcome(world.batch_record(a.batch_id), a.discount)[0])
        for a in body.actions])


@app.get("/day/{day}/context", response_model=DayContext)
async def day_context(day: int, seed: int = 42) -> DayContext:
    return DayContext(**world.context(seed, day))


@app.get("/batches/{batch_id}", response_model=A.BatchRecord)
async def batch(batch_id: str) -> A.BatchRecord:
    return A.BatchRecord(**world.batch_record(batch_id))
