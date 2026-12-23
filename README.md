# learning

learning-service: nightly observer, critic, curator, curve.

- **Owner:** C
- **Port:** 8006

## Endpoints

- `GET /health`
- `GET /curve`
- `POST /mode`
- `POST /nightly/{sim_day}`

Stub endpoints answer **501** `{"todo": "C"}`; request and response models come from `dsd_contracts.api` (see `docs/spec/03-http-apis.md`).

## Run

```bash
uv sync --all-packages            # from the repo root
cd services/learning
uv run pytest
uv run uvicorn app.main:app --reload --port 8006
```
