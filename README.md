<!-- repo-header -->
# dsd-learning

Part of Dead Stock Doctor: the whole system, its docs and how to run it are in [dead-stock-doctor/dsd-platform](https://github.com/dead-stock-doctor/dsd-platform).

**In short:**

- The nightly learning job: replays each batch at every discount and measures regret.
- A critic (LLM, or rules without a model) turns the worst cases into lessons in memory.
- Updates the pricing bandit's posteriors and learns from B2B offer outcomes.
- Serves the learning curve (`/curve`), post-mortems and daily business reports.
- Learning can be switched off for experiments (`POST /mode`).

- **Owner:** Person C, team `@dead-stock-doctor/team-ai`
- **Port:** 8006
- **Image:** `ghcr.io/dead-stock-doctor/dsd-learning:<git sha>` (and `:main`)

## Endpoints

- `GET /about`
- `POST /admin/reset`
- `GET /curve`
- `POST /events`
- `GET /health`
- `GET /metrics`
- `GET /mode`
- `POST /mode`
- `GET /nightly/{sim_day}`
- `POST /nightly/{sim_day}`
- `POST /offers/learn/{sim_day}`
- `GET /outcomes`
- `GET /postmortems/{sim_day}`
- `GET /regret/{sim_day}`
- `GET /reports/daily`
- `GET /runs`
- `POST /whatif/parse`

## Run

```sh
docker build -t dsd-learning . && docker run --env-file .env -p 8006:8006 dsd-learning
# or the whole system: see dsd-platform (make clone-all && make up)
```

## Test

```sh
uv sync
uv run ruff check .
uv run pytest -q
```

The database tests need Postgres with pgvector: set `DATABASE_URL` and `TEST_DATABASE_URL` to `postgresql+asyncpg://dsd:dsd@localhost:5432/dsd` (CI starts `pgvector/pgvector:pg16`); without them they skip or use SQLite.

<!-- /repo-header -->

# learning

learning-service: the nightly loop that turns regret into lessons and posteriors. Schema `learning`.

- **Owner:** C
- **Port:** 8006 (runs `alembic upgrade head` on container start)

Consumes `dsd.outcome.recorded` (stored with its actions) and `dsd.day.closed` (runs the nightly job) as consumer
group `learning`, skipping `event_id`s in `seen:learning` (`app/bus.py`, TODO: replace with dsd_common).
The job is idempotent per `(sim_day, learning_on)`:

1. **Observer** — simulator `POST /replay` once per arm; `regret = best − revenue` → `learning.batch_regret`.
2. **Critic** — GPT-4o (`AZURE_OPENAI_CHAT_CRITIC`) on the 3 worst batches → ≤ 3 lessons. The situation is always
   `sim.situation_text(batch, context)` (batch from inventory `GET /batches/{id}`, context from simulator
   `GET /day/{day}/context`), never the model's, and so is the category.
   Falls back to a rule-based critic when Azure is not configured.
3. **Curator** — an existing lesson with similarity > 0.90, the same situation and the same `suggested_discount` →
   append evidence (a candidate drawn again on a later night goes active, on probation), else a new candidate.
   When replay supports a candidate again and the critic did not repeat it, code adds the confirmation.
   If embeddings fail, the night goes on without new lessons.
4. **Feedback** — each cited lesson: success if the batch's regret < the latest earlier regret in its category and bucket.
5. **Posteriors** — `replay_best` (default): the best allowed replayed arm gets `α += 5`, the arm used, if another,
   `β += 5`. `POSTERIOR_UPDATE=sell_through`: `α += 5·sold`, `β += 5·(1 − sold)` per action. One `PUT /posteriors`.
   **Sell-through rates** (`st:` keys, for the agents' rupee forecasts): per arm, shelf units sold / units left when the
   last markdown started. The day's `sale.completed` events separate those units from earlier, offer and café sales,
   which `/replay` adds together. A batch whose events do not add up to its outcome is skipped.
6. **Curve** — `learning.daily_regret`, written last, so a curve point means the night is complete.

With learning off (`LEARNING_ENABLED=false` or `POST /mode`), only regret and the curve are stored.

## Endpoints

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | |
| GET | `/curve` | `list[CurvePoint {sim_day, regret_on, regret_off}]` |
| GET | `/postmortems/{sim_day}?learning=` | `PostMortem`: regret on/off, 3 worst batches, the night's lessons (D58) |
| GET | `/runs` | `list[LearningRun]`: days, total and mean regret per mode (D58) |
| POST | `/mode` | `{learning}` |
| POST | `/nightly/{sim_day}` | manual trigger → `NightlyResult {sim_day, status: done|skipped}` |

C-internal (hidden from OpenAPI): `GET /mode`, `GET /nightly/{sim_day}` (summary), `GET /regret/{sim_day}`,
`POST /events` (HTTP twin of the bus), `POST /admin/reset` (dev only).

## Dev tools (until A's simulator and B's orchestrator exist)

```bash
cd services/learning
uv run uvicorn devtools.fake_sim:app --port 8004    # replay + day context; run it on 8002 too for inventory
uv run python devtools/fake_day.py --day 1 --seed 42 -v   # builds AgentTasks like B, asks pricing_agent, publishes to Redis
```

## Run

```bash
cd services/learning
DATABASE_URL=... REDIS_URL=... uv run pytest     # integration tests need the compose db and redis
uv run alembic upgrade head && uv run uvicorn app.main:app --reload --port 8006
```
