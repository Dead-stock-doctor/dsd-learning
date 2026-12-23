"""learning (C, :8006): learning-service: nightly observer, critic, curator, curve. Stub: endpoints answer 501 until C builds them."""
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from dsd_contracts import api as A

SERVICE, OWNER = "learning", "C"
app = FastAPI(title="learning", description="learning-service: nightly observer, critic, curator, curve")


def todo() -> JSONResponse:
    return JSONResponse(status_code=501, content={"todo": OWNER})


@app.get("/health")
async def health() -> dict:
    return {"service": SERVICE, "status": "ok"}


@app.get("/curve", response_model=list[A.CurvePoint])
async def curve():
    return todo()


@app.post("/mode", response_model=A.ModeIn)
async def set_mode(body: A.ModeIn):
    return todo()


@app.post("/nightly/{sim_day}", response_model=A.NightlyResult)
async def nightly(sim_day: int):
    return todo()
