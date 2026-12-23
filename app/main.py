"""learning (C, :8006): nightly observer, critic, curator, curve. Milestone 1: valid empty responses."""
from fastapi import FastAPI

from dsd_contracts import api as A

from .logging_setup import setup_logging
from .settings import settings

SERVICE = "learning"
log = setup_logging(SERVICE, settings.log_level)
app = FastAPI(title=SERVICE, description="learning-service: nightly observer, critic, curator, curve")


class State:
    learning_on: bool = settings.learning_enabled


state = State()


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


@app.get("/curve", response_model=list[A.CurvePoint])
async def curve() -> list[A.CurvePoint]:
    return []


@app.post("/mode", response_model=A.ModeIn)
async def set_mode(body: A.ModeIn) -> A.ModeIn:
    state.learning_on = body.learning
    return A.ModeIn(learning=state.learning_on)


@app.post("/nightly/{sim_day}", response_model=A.NightlyResult)
async def nightly(sim_day: int) -> A.NightlyResult:
    return A.NightlyResult(sim_day=sim_day, status="done")
