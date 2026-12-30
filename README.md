# ResolveAI

**An AI copilot for customer support agents.** ResolveAI classifies each support message into an intent, says clearly when it is unsure or the topic is not covered, drafts a reply grounded in approved answers with citations, and learns from every agent correction.

> **Status at a glance (read this first)**
>
> | | |
> |---|---|
> | Code written | Phases 0–4 (all planned phases) |
> | Verified on real data | The promoted MPNet model with confidence-adjusted OOD scoring met all four current Bitext/Banking77 evaluation targets. See `docs/MODEL_CARD.md`; independent customer data is still needed. |
> | Verified locally | Backend lint and 85 tests pass. Frontend type-check, lint, and production build pass (Vite reports a large-chunk warning). |
> | Not yet run | Hosted deployment, OpenTelemetry collector, drift checks on customer traffic, non-dry-run model promotion |
> | Next action | Choose a demo host and provision a deployment-safe model/RAG artifact source. The current model footprint exceeds Render free web memory. Human draft ratings remain deferred. See [What's left](#whats-left). |
>
> No paid API or token is required. The default LLM is a local Ollama model. API-key fields exist as `__REPLACE...` placeholders for optional hosted LLMs and for production auth.

---

## Contents

1. [How it works](#how-it-works)
2. [Status by phase](#status-by-phase)
3. [What's left](#whats-left)
4. [Quick start](#quick-start)
5. [Configuration and API keys](#configuration-and-api-keys)
6. [API reference](#api-reference)
7. [Repository map](#repository-map)
8. [Commands](#commands)
9. [Testing](#testing)
10. [Known issues and assumptions](#known-issues-and-assumptions)
11. [Branches and history](#branches-and-history)

---

## How it works

```mermaid
flowchart LR
    M[Customer message] --> R[PII redaction]
    R --> C[Intent classifier<br/>char TF-IDF + MiniLM → logistic regression<br/>temperature-calibrated]
    C --> O{Similar to any<br/>known intent?}
    O -->|No| OOS[out_of_scope]
    O -->|Yes| A{Confidence ≥<br/>acceptance threshold?}
    A -->|Yes| ACC[accepted]
    A -->|No| REV[needs_review]
    ACC --> K[Retrieve approved answers<br/>memory or pgvector]
    REV --> K
    K --> L[LLM drafts reply with citations<br/>Ollama or OpenAI-compatible]
    L --> G[Guardrails<br/>citations checked, refuse if unsupported]
    G --> DB[(Tickets, predictions,<br/>feedback, audit)]
    DB --> Q[Review queue<br/>least confident first]
    Q --> FB[Agent corrects intent,<br/>approves/edits/rejects draft]
    FB --> T[retrain.py<br/>promote only if eval gate passes]
    T --> C
```

**Design rules (keep these when changing code):**

- The classifier assigns intents. The LLM only drafts replies; it never classifies.
- Thresholds are derived from validation data at training time and stored in model metadata, never hardcoded.
- Message text is redacted before it reaches the LLM or the database, and is never logged.
- External services (LLM, vector store, MLflow, tracing) sit behind thin interfaces and are optional. The app must start and classify without any of them.
- Every new feature gets stub-based unit tests that run without a trained model, network, or database server.

**Success targets** (from `docs/VISION.md`, enforced by `evaluate.py`):

| Metric | Target |
|---|---|
| Share of accepted predictions that are correct | ≥ 97% |
| Banking77 messages rejected as out of scope | ≥ 90% |
| In-scope messages wrongly rejected | ≤ 5% |
| Prediction latency, 95th percentile (CPU) | < 200 ms |

---

## Status by phase

Legend: ✅ verified · 🧪 unit-tested with stubs only · 📝 written, not executed · ⬜ not started

| Phase | Scope | Status | What has actually been checked |
|---|---|---|---|
| **0 · Foundation** | Reproducible training, dataset download, config, startup model loading, pytest | 🧪 / 📝 | Raw Bitext and Banking77 files passed schema checks; real-data preprocessing, training, evaluation, and startup with the promoted model ran. Dataset downloader was not rerun because raw files were already present. |
| **1 · Trust** | Temperature calibration, out-of-scope detector, data-driven thresholds, 3-way decision, `evaluate.py`, model card, hand-written eval set | ✅ | The promoted MPNet model with confidence-adjusted OOD scoring met all four evaluation targets on Bitext/Banking77 test splits. Hand-written intent labels match model classes. The test splits were used during experimentation; independent customer data is still needed. See `docs/MODEL_CARD.md`. |
| **2 · Copilot** | LLM clients (Ollama, OpenAI-compatible), retrieval (in-memory, pgvector), prompt + citation guardrails, PII redaction, `/assist`, `/assist/stream` | 🧪 / 📝 | Copilot flow and guardrail branches tested with stubs. Local Ollama requests returned drafts; a 30-case sample and AI-judge report are available, with human draft review still open. Postgres/pgvector 0.8.5 was started locally, migration `0001` applied, 5,400 answers indexed, and `/assist` returned four sources from the pgvector store. |
| **3 · Learning loop** | SQLAlchemy models, Alembic migration, review queue, feedback, insights, `retrain.py` with promotion gate, MLflow hook, model registry, model hot-reload | 🧪 / 📝 | assist → queue → feedback → insights tested end to end on SQLite. Migration upgrade/downgrade verified on SQLite. Dry-run candidates trained and evaluated in isolated SQLite databases; no production model was promoted. Postgres/pgvector was exercised by `/assist`. MLflow 3.19.0 recorded a finished dry-run. The model registry API is covered by SQLite stub tests, and a live API run returned the loaded model version; the UI builds and shows it. A production stage transition and model hot-reload remain unverified. |
| **4 · Production** | API-key auth, rate limiting, structlog, Prometheus metrics, OpenTelemetry, PSI drift, Dockerfiles, docker compose, GitHub Actions CI | 🧪 / 📝 | Backend and web images built. Compose API, web, Postgres, MLflow, Prometheus, and Grafana are running locally. Prometheus is ready and its `resolveai-api` target is up; Grafana health is OK and the provisioned ResolveAI dashboard is listed. API health is healthy with the model loaded; a prediction through the web proxy returned `cancel_order`. Compose `/assist` used the existing host Ollama `llama3.2:3b` and returned a cited draft. Local backend lint/tests and frontend type-check/lint/build passed. GitHub Actions run `52367914531` for commit `583242a` succeeded: backend, frontend, model-eval-gate, and docker all passed. Tracing has no configured collector. Current local Compose auth is enabled with a separate `RESOLVEAI_API_KEYS` value embedded into the web build; direct unauthenticated `/api/v1/model` returned 401, authenticated direct and web-proxy requests returned 200, and browser analyzer/review/insights requests worked. Public deployment keys, SSO/gateway controls, admin-key separation, and Presidio remain open. A 7-day drift run now has 8 local realistic-traffic predictions and exited 2 with both confidence and intent PSI in the alert range; the small sample is not reliable enough for model action. |
| **Frontend** | Analyzer with draft panel and citations, review queue page, insights charts, API-key header | ✅ | `tsc`, `vite build`, and `eslint` pass. The analyzer streamed a live Ollama draft token by token; review queue, insights, and approve/edit/reject actions were manually checked by the user against the live backend. |
| **5 · Agent (optional)** | LangGraph agent with tools and human approval | ⬜ | Not started by design. Only after Phase 3 shows the model is trustworthy. |

---

## What's left

Work top to bottom. Each item lists how to know it is done.

### P0 — Blocking (nothing is proven until these pass)

- [x] **Train on real data.** Bitext/Banking77 training and evaluation completed; all four targets are met in `docs/MODEL_CARD.md`.
  `python -m app.download_datasets && python -m app.prepare_datasets && python -m app.experiments.classification.train_hybrid && python -m app.experiments.evaluate`
- [x] **Verify hand-written intent labels.** `evaluate` reported no unknown labels for the trained candidates.
- [x] **Full test suite with model present.** `pytest` passed: 85 passed, 0 skipped, using the promoted model and stubbed draft-evaluation and registry tests.
- [x] **Investigate target misses.** Initial centroid-only candidates missed targets. A confidence-adjusted OOD score was calibrated on validation data without weakening targets; the final evaluation met all four metrics. The previous model is retained under the ignored model archive.

### P1 — Make the copilot real

- [x] **Run with Ollama.** Local `llama3.2:3b` returned `draft_status: drafted` with a citation for a clear in-scope message through `/api/v1/assist`.
- [ ] **Tune retrieval.** `RESOLVEAI_MIN_RETRIEVAL_SCORE` (default 0.35) and the prompt in `app/llm/prompts.py` are untuned guesses. A 30-case local Ollama sample is saved in `backend/eval/draft_review_sample.csv`: 5 cited drafts, 15 uncited drafts, 10 out-of-scope routes; 7 of 27 in-scope cases were routed out of scope. Retrieved top-source scores were 0.637–0.909, so the failures are not explained by the current 0.35 floor alone. A prompt wording pilot did not improve citation outcomes (4/6 cited both before and after); that edit was reverted. Human ratings are pending; do not tune the threshold until the sample is reviewed. **Done when** drafts for the hand-written set are judged acceptable by a human on a sample of ~30.
- [ ] **Draft quality evaluation.** `app/experiments/evaluate_drafts.py` is implemented and ran with local `qwen3:8b` on the 30-case sample. It scored 20 returned drafts: mean relevance 4.85/5, mean groundedness 4.5/5, 5 passed the assistive gate, and 15 were missing citations. Results are in `backend/eval/draft_eval_report.json` and `backend/eval/draft_review_ai_judged.csv`. These are AI-judge estimates, not human ratings. **Done when** reviewed draft metrics are documented in the model card.
- [x] **Frontend streaming.** The UI consumes `POST /api/v1/assist/stream` (SSE: `prediction`, `token`…, `done`). A live browser run showed the Ollama draft appearing token by token and completed with a cited reply.
- [x] **Smoke-test the UI in a browser** against the live backend: the user confirmed analyzer, review queue (approve / edit / reject), and insights charts work.

### P2 — Persistence and learning loop on real infrastructure

- [x] **Postgres + pgvector.** Started the local `pgvector/pgvector:pg16` service, applied Alembic revision `0001`, indexed 5,400 knowledge answers, and verified `/api/v1/assist` returned four `cancel_order` sources from pgvector.
- [x] **Run `retrain.py` once (dry run).** Used one isolated SQLite feedback correction with the Bitext/Banking77 data, trained and evaluated a candidate, and confirmed the DB recorded stage `candidate` and the log said `Not promoted: dry run`. Fixed the exporter to include `banking77_validation.csv`, which training requires. Candidate artifacts and scratch DB stayed outside production model storage; no live review feedback was used.
- [x] **MLflow.** Started the Compose MLflow service at `http://127.0.0.1:5000` (localhost-only), installed the optional client with `pip install mlflow`, and ran `retrain.py --dry-run` with `RESOLVEAI_MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. The run finished and its params/metrics were confirmed through the MLflow API. This verification used an isolated temporary SQLite database with zero feedback corrections and did not promote a model. On Windows, set `PYTHONIOENCODING=utf-8` so MLflow can print its run link.
- [x] **Model registry stages.** Added API-key-protected `GET /api/v1/admin/models`, returning registered versions and the loaded model fallback without exposing artifact paths. The overview card shows the active version and registry stage. Two stub-backed SQLite API tests pass; a live API smoke check returned the saved model's trained timestamp. Frontend type-check, lint, and build pass. No production version row or promotion transition was present in the smoke database.

### P3 — Production readiness

- [x] **Build images.** `docker compose build api web` built both images; the backend installed CPU-only PyTorch from the configured PyTorch index.
- [x] **Bring up the stack.** `docker compose up -d --build` started API, web, Postgres, and Ollama. Web/API/Postgres are bound to localhost; the Ollama container stays on the Docker network because the host already uses port `11434`. Postgres is healthy, `http://127.0.0.1:8000/health` reports `healthy`, `http://127.0.0.1:8080/` returns 200, and a prediction through the web proxy returned `cancel_order`. Draft generation is verified in the next item via the existing host Ollama model.
- [x] **Use the existing Ollama model from Compose.** The host has `llama3.2:3b`; set the ignored root `.env` value `RESOLVEAI_LLM_BASE_URL=http://host.docker.internal:11434`. Verified the Compose API container can reach the host Ollama tags endpoint and `/api/v1/assist` through the web proxy returned `draft_status: drafted`, `llm_model: llama3.2:3b`, and one citation. Keep host Ollama running while using the Compose app.
- [ ] **Provide hosted model and RAG assets.** `backend/.dockerignore` excludes `app/models/`, so a freshly built API image lacks the trained classifier artifacts. `data/processed/` is ignored and the image does not contain the knowledge CSV. Put the model in a private artifact store and provide a deployment import/seed path for the knowledge corpus; verify `/health`, prediction, and cited `/assist` after deployment.
- [ ] **Fit the free API compute plan.** The local API container used 566 MiB after loading MPNet with one worker. Render's free web service has 512 MB RAM, so this model is over that limit on the measured setup. Use a host with enough memory or train/re-evaluate a smaller embedding model before choosing a smaller plan.
- [ ] **Configure hosted frontend routing and identity.** The API now honors `PORT`; frontend builds accept `VITE_API_BASE_URL`. Set that URL and `RESOLVEAI_CORS_ORIGINS` to the deployed frontend origin. `VITE_API_KEY` is compiled into public JavaScript and is visible to visitors; use a real user-authentication/gateway layer for a public service.
- [ ] **Choose hosted draft generation.** The verified Ollama endpoint is on the developer's machine and is not reachable by a public deployment. Configure an available hosted OpenAI-compatible provider, or deploy a classification-only demo with `RESOLVEAI_LLM_PROVIDER=none`.
- [x] **CI.** GitHub Actions run `52367914531` for current `main` commit `583242a` completed successfully. Backend, frontend, model-eval-gate, and docker jobs all passed; the model gate trained/evaluated the real model and `evaluate --strict` passed. Local equivalents also passed.
- [x] **Observability.** Started `docker compose --profile observability up -d`. Prometheus is ready and scraping `api:8000/metrics` (`resolveai-api` target is up); Grafana health is OK and the provisioned **ResolveAI Operations** dashboard is available at `http://127.0.0.1:3000/d/resolveai-operations/resolveai-operations`. Panels cover prediction decisions, confidence histogram buckets, draft outcomes, and API p95 latency. Prometheus and Grafana ports bind to localhost only.
- [ ] **Drift.** Ran `python -m app.monitoring.drift --days 7` in Compose after local realistic traffic. It found 8 predictions and exited 2: confidence PSI 1.6779 (`alert`), intent PSI 6.6663 (`alert`). The sample is too small and synthetic/realistic rather than real customer traffic, so do not act on the alert. Collect meaningful real customer traffic, rerun, then schedule drift (cron/CI) and alert on exit code 2.
- [ ] **Security hardening.** Current local Compose auth is enabled with a separate `RESOLVEAI_API_KEYS` value and the web build embeds the same key. Direct unauthenticated `/api/v1/model` returned 401; authenticated direct and web-proxy requests returned 200; browser analyzer, review queue, and insights requests worked. Set deployment-specific keys and SSO/gateway controls before public exposure. Consider replacing regex PII redaction (`app/security/pii.py`) with Microsoft Presidio. `/api/v1/admin/reload-model` uses the same API key as everything else; split admin keys if needed.
- [ ] **Rate limiting across workers.** slowapi uses in-memory storage, so limits are per process. Use Redis storage for multi-worker or multi-instance deployments.

### P4 — Optional

- [ ] Phase 5 agent (LangGraph) with mock tools (`lookup_order`, `refund_status`) and human approval before any action.
- [ ] Hybrid retrieval (full-text + vector with reciprocal rank fusion) and a cross-encoder re-ranker.
- [ ] Conformal prediction sets for the review queue.

---

## Quick start

**Prerequisites:** macOS or Linux, Python 3.11, Node 20+, internet access once (≈ 110 MB of datasets and model downloads). Docker and Ollama are optional.

### 1. Backend

```bash
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env                 # optional; defaults work for local development
```

> Corporate network? Use your internal mirror: `pip install -r requirements-dev.txt --index-url <mirror>`.

### 2. Train and evaluate (required once)

```bash
python -m app.download_datasets                          # data/raw/ + caches MiniLM
python -m app.prepare_datasets                           # data/processed/
python -m app.experiments.classification.train_hybrid    # app/models/saved/
python -m app.experiments.evaluate                       # eval_report.json + docs/MODEL_CARD.md
pytest
```

### 3. Run

```bash
uvicorn app.main:app --reload          # http://127.0.0.1:8000/docs
```

```bash
cd frontend && npm install && npm run dev    # http://localhost:5173 (proxies /api to :8000)
```

Without an LLM the app still classifies; drafts show `llm_disabled` or `llm_error`. To enable drafts locally:

```bash
brew install ollama && ollama serve &      # or download from https://ollama.com
ollama pull llama3.1:8b
```

### 4. Full stack with Docker (optional)

```bash
cp .env.example .env                   # replace every __REPLACE value
docker compose up -d --build
docker compose exec ollama ollama pull llama3.1:8b
docker compose exec api python -m app.rag.index_knowledge
# Web: http://localhost:8080   API: http://localhost:8000/docs
```

---

## Configuration and API keys

All backend settings are `RESOLVEAI_*` environment variables, defined in `backend/app/core/config.py` and documented in `backend/.env.example`. **Any value starting with `__REPLACE` is treated as unset**, so the templates are safe to copy as-is.

### Placeholders you may need to replace

| Placeholder | File | Needed when | How to get it |
|---|---|---|---|
| `RESOLVEAI_LLM_API_KEY=__REPLACE_WITH_LLM_API_KEY__` | `backend/.env`, root `.env` | Only if `RESOLVEAI_LLM_PROVIDER=openai` | Your OpenAI / Azure OpenAI / internal gateway key. **Not needed for Ollama.** |
| `RESOLVEAI_API_KEYS=__REPLACE_WITH_API_KEY__` | `backend/.env`, root `.env` | Production (auth is **off** when empty) | `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `POSTGRES_PASSWORD=__REPLACE_WITH_DB_PASSWORD__` | root `.env` | docker compose | Any strong password |
| `GRAFANA_ADMIN_PASSWORD=__REPLACE_WITH_GRAFANA_PASSWORD__` | root `.env` | `--profile observability` | Any strong password |
| `VITE_API_KEY=__REPLACE_WITH_API_KEY__` | `frontend/.env.local` | Frontend calling an API with auth on | Same value as one of `RESOLVEAI_API_KEYS` |

> The frontend API key is visible to anyone who loads the page. That is acceptable for an internal agent tool behind SSO; for anything public, put the API behind a gateway that injects the key server-side.

### Key settings

| Variable | Default | Purpose |
|---|---|---|
| `RESOLVEAI_DECISION_THRESHOLD` | from model metadata (fallback 0.70) | Minimum calibrated confidence to auto-accept |
| `RESOLVEAI_OOD_THRESHOLD` | from model metadata | Minimum centroid similarity to count as in scope |
| `RESOLVEAI_LLM_PROVIDER` | `ollama` | `none` \| `ollama` \| `openai` |
| `RESOLVEAI_LLM_MODEL` | `llama3.1:8b` | Model name for the provider |
| `RESOLVEAI_LLM_BASE_URL` | `http://localhost:11434` | Ollama URL, or OpenAI-compatible base including `/v1` |
| `RESOLVEAI_VECTOR_STORE` | `memory` | `memory` \| `pgvector` |
| `RESOLVEAI_MIN_RETRIEVAL_SCORE` | `0.35` | Below this, no draft is attempted (untuned) |
| `RESOLVEAI_DATABASE_URL` | `sqlite:///backend/resolveai.db` | Use `postgresql+psycopg://…` in production |
| `RESOLVEAI_MLFLOW_TRACKING_URI` | empty (off) | Enables MLflow logging in `retrain.py` |
| `RESOLVEAI_RATE_LIMIT` | `60/minute` | Default per-IP limit (`/assist` is 30/minute) |
| `RESOLVEAI_LOG_JSON` | `false` | JSON logs for production |
| `RESOLVEAI_OTEL_ENDPOINT` | empty (off) | OTLP HTTP endpoint for tracing |

---

## API reference

Interactive docs at `/docs` when the server runs. All `/api/v1/*` routes require `X-API-Key` when `RESOLVEAI_API_KEYS` is set.

| Method | Path | Phase | Purpose |
|---|---|---|---|
| GET | `/health` | 0 | `healthy` when the model is loaded, `degraded` otherwise |
| GET | `/metrics` | 4 | Prometheus metrics |
| GET | `/api/v1/model` | 1 | Model name, thresholds, validation metrics |
| GET | `/api/v1/admin/models` | 3 | Registered model versions and the active version |
| POST | `/api/v1/predict` | 0–1 | Intent + `accepted` / `needs_review` / `out_of_scope` |
| POST | `/api/v1/assist` | 2 | Prediction + cited draft reply + sources; saves the ticket unless `"save": false` |
| POST | `/api/v1/assist/stream` | 2 | Same as `/assist` over SSE: `prediction`, `token`…, `done` |
| GET | `/api/v1/review-queue` | 3 | Open tickets needing review, smallest confidence margin first |
| POST | `/api/v1/feedback` | 3 | Agent's corrected intent and draft action (`approved` / `edited` / `rejected`) |
| GET | `/api/v1/insights?days=7` | 3 | Volume, decision mix, automation rate, agent agreement |
| POST | `/api/v1/admin/reload-model` | 3 | Reload model artifacts after `retrain` promotes a new version |

**`draft_status` values** returned by `/assist`: `drafted`, `out_of_scope`, `llm_disabled`, `no_relevant_sources`, `insufficient_context`, `uncited_draft` (draft kept but flagged), `llm_error`, `skipped`.

---

## Repository map

```text
.
├── README.md                     ← you are here
├── AGENTS.md                     ← rules for AI coding agents
├── docker-compose.yml            api, web, postgres(pgvector), ollama; profiles: observability, mlops
├── .env.example                  root secrets for compose (placeholders)
├── .github/workflows/ci.yml      lint, test, migrations, eval gate (main only), frontend, docker build
├── ops/                          prometheus.yml, grafana datasource
├── docs/
│   ├── VISION.md                 product direction, settings, targets
│   ├── ARCHITECTURE.md           phase-by-phase design
│   ├── CHECKPOINTS.md            Phase 1 checkpoint log
│   └── MODEL_CARD.md             generated by evaluate.py (absent until first real run)
├── data/                         raw/ processed/ synthetic/  (git-ignored contents)
├── backend/
│   ├── .env.example              every RESOLVEAI_* setting with placeholders
│   ├── requirements.txt / requirements-dev.txt / pyproject.toml (ruff)
│   ├── Dockerfile / alembic.ini / alembic/versions/0001_initial_schema.py
│   ├── eval/handwritten.csv      138 realistic messages (108 in scope, 30 out of scope)
│   ├── tests/                    pytest suite; conftest.py has stubs and isolates DB/LLM/auth
│   └── app/
│       ├── main.py               app factory: logging, CORS, rate limit, metrics, tracing, routers
│       ├── core/config.py        all settings
│       ├── api/                  prediction.py (Phase 0-1), copilot.py (Phase 2-3 + admin)
│       ├── schemas/              Pydantic request/response models
│       ├── services/
│       │   ├── intent_service.py      classifier + calibration + OOD similarity
│       │   ├── decision_engine.py     3-way routing
│       │   ├── prediction_service.py  wires the two; resolves thresholds
│       │   ├── copilot_service.py     redact → classify → retrieve → draft → guardrails
│       │   └── ticket_service.py      persistence, review queue, feedback, insights
│       ├── ml/                   calibration.py, ood.py, thresholds.py (targets live here)
│       ├── llm/                  base.py (protocol), ollama.py, openai_compat.py, factory.py, prompts.py
│       ├── rag/                  retriever.py (memory), pgvector_store.py, index_knowledge.py
│       ├── db/                   models.py, session.py
│       ├── security/             auth.py, rate_limit.py, pii.py
│       ├── monitoring/           logging.py, metrics.py, tracing.py, drift.py
│       ├── experiments/
│       │   ├── classification/train_hybrid.py   training (used by the API)
│       │   ├── evaluate.py       target checks, report, model card
│       │   └── retrain.py        feedback retraining with promotion gate
│       ├── download_datasets.py / prepare_datasets.py
│       └── models/saved/         trained artifacts (git-ignored)
└── frontend/
    ├── Dockerfile / nginx.conf
    └── src/
        ├── App.tsx               shell, navigation (#home, #review, #insights), analyzer
        ├── api.ts                typed API client
        ├── components/DraftPanel.tsx
        └── pages/ReviewQueuePage.tsx, InsightsPage.tsx
```

---

## Commands

Run from `backend/` with the virtual environment active.

| Task | Command |
|---|---|
| Download data + cache embeddings | `python -m app.download_datasets` |
| Prepare splits | `python -m app.prepare_datasets` |
| Train | `python -m app.experiments.classification.train_hybrid [--C 10] [--embedding-model …]` |
| Evaluate | `python -m app.experiments.evaluate [--strict]` |
| Evaluate draft quality with local Ollama judge | `python -m app.experiments.evaluate_drafts --judge-model qwen3:8b` |
| Retrain from feedback | `python -m app.experiments.retrain [--dry-run]` |
| Index knowledge into pgvector | `python -m app.rag.index_knowledge` |
| Drift check | `python -m app.monitoring.drift --days 7` |
| Migrations | `alembic upgrade head` / `alembic revision --autogenerate -m "…"` |
| Serve | `uvicorn app.main:app --reload` |
| Lint | `ruff check app tests alembic/env.py` |
| Test | `pytest` |

Frontend (`frontend/`): `npm run dev`, `npm run build`, `npx eslint src`.

---

## Testing

- `pytest` runs **without** a trained model, network, LLM, or database server. `tests/conftest.py` sets a temporary SQLite database, disables rate limiting and auth, sets `LLM_PROVIDER=none`, and provides `StubIntentService`.
- Tests marked `requires_model` skip automatically until `app/models/saved/` exists.
- Current result: **85 passed, 0 skipped**.

| File | Covers |
|---|---|
| `test_decision_engine.py` | 3-way routing, threshold resolution |
| `test_prediction_schema.py` | Request/response validation |
| `test_prediction_api.py` | `/predict`, `/model`, `/health`, error handling, 503 without model |
| `test_prediction_service.py` | Service wiring; real-model checks (skipped until trained) |
| `test_ml.py` | Calibration, ECE, centroids, threshold selection |
| `test_evaluate.py` | Report metrics, target gate, model card rendering |
| `test_evaluate_drafts.py` | Draft judge parsing, scoring, and report summary (stubbed) |
| `test_model_registry.py` | Model-version listing and active-version fallback with SQLite |
| `test_copilot.py` | PII, citations, placeholders, retriever, every draft guardrail, SSE events, assist → queue → feedback → insights, auth |

**Not covered by any test:** real LLM HTTP calls (`ollama.py`, `openai_compat.py` request/stream parsing), `pgvector_store.py`, `retrain.py`, `drift.main()`, `index_knowledge.py`, tracing, Docker, compose, CI.

---

## Known issues and assumptions

| # | Issue | Impact | Where |
|---|---|---|---|
| 1 | Bitext is synthetic and template-generated | Bitext metrics overstate real-world accuracy; trust the hand-written results more | `docs/MODEL_CARD.md` |
| 2 | Original hybrid training code was lost; `train_hybrid.py` is a reconstruction | Accuracy will differ from the original prototype's reported numbers | `train_hybrid.py` |
| 3 | Hand-written labels assume Bitext's 27 intent names | Unknown labels are skipped with a warning | `eval/handwritten.csv` |
| 4 | Out-of-scope detection is centroid cosine similarity | Simple and fast; may need a stronger method (e.g. Mahalanobis, energy score) if the Banking77 target is missed | `app/ml/ood.py` |
| 5 | Regex PII redaction | Misses names and street addresses | `app/security/pii.py` |
| 6 | In-memory rate limiting | Per-process only | `app/security/rate_limit.py` |
| 7 | In-memory retriever embeds up to 200 answers per intent at startup | Adds startup time; use pgvector for larger knowledge bases | `app/rag/retriever.py` |
| 8 | `retrain.py` re-uses the same validation split each time | Repeated tuning on one split can overfit thresholds; rotate or hold out a fresh split periodically | `app/experiments/retrain.py` |
| 9 | Frontend bundle > 500 kB (recharts) | Vite warning only; code-split `InsightsPage` with `React.lazy` if it matters | `frontend/src/App.tsx` |

---

## Branches and history

Work is stacked; each branch builds on the previous one.

| Branch | Contents |
|---|---|
| `main` | Original prototype |
| `phase-0-foundation` | Reproducible training, config, startup loading, pytest |
| `phase-1-trust` | Calibration, OOD, thresholds, evaluation, model card, docs |
| `phase-2-4-scaffold` | Copilot, persistence, learning loop, production infrastructure, frontend pages, this README |

Merge in order: `phase-0-foundation` → `phase-1-trust` → `phase-2-4-scaffold` → `main`.
