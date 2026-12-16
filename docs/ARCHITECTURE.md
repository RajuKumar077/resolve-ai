# ResolveAI Architecture

## Target system

```mermaid
flowchart LR
    UI[React UI<br/>Analyzer · Review queue · Insights] --> API[FastAPI]
    subgraph Core["Core"]
        CL[Hybrid classifier]
    end
    subgraph P1["Phase 1 · Trust"]
        CAL[Temperature calibration] --> OOD[Out-of-scope detector] --> DEC[3-way decision]
    end
    subgraph P2["Phase 2 · Copilot"]
        RET[Hybrid retrieval<br/>pgvector + full-text] --> LLM[LLM via Ollama<br/>structured output + citations]
    end
    subgraph P3["Phase 3 · Learn"]
        FB[(Postgres<br/>tickets · feedback · audit)] --> TR[Retrain + eval gate] --> REG[MLflow registry]
    end
    API --> CL --> CAL
    DEC --> RET
    DEC --> FB
    REG -.new model.-> CL
```

## Request flow (Phase 1)

1. `POST /api/v1/predict` validates the message (1–5,000 characters).
2. `IntentService` builds character TF-IDF + normalized MiniLM features and returns temperature-calibrated top-k probabilities and an out-of-scope score (cosine similarity to the nearest intent centroid).
3. `DecisionEngine` applies, in order:
   - similarity < out-of-scope threshold → `out_of_scope`
   - probability ≥ acceptance threshold → `accepted`
   - otherwise → `needs_review`

## Phases

| Phase | Scope | Main technology |
|---|---|---|
| 0 · Foundation ✅ | Reproducible training, config, startup model loading, pytest | scikit-learn, pydantic-settings, pytest |
| 1 · Trust (code done) | Calibration, out-of-scope detection, data-driven thresholds, evaluation report, model card | Temperature scaling, centroid similarity, risk–coverage analysis |
| 2 · Copilot (code done) | Grounded reply drafting with citations, `POST /api/v1/assist` and `/assist/stream` | In-memory or pgvector retrieval, Ollama or OpenAI-compatible LLM, server-sent events |
| 3 · Learn (code done) | Review queue, agent corrections, retraining with an evaluation gate | SQLAlchemy 2, Alembic, SQLite/Postgres, MLflow (optional) |
| 4 · Production (code done) | Containers, CI, observability, security | Docker Compose, GitHub Actions, structlog, Prometheus, OpenTelemetry, slowapi, regex PII redaction |
| 5 · Agent (optional) | Tool-using agent with human approval | LangGraph |

"Code done" means written and unit-tested with stubs; see the root `README.md` for what has actually been executed.

## Model artifacts

Stored in `backend/app/models/saved/` (not committed):

| File | Contents |
|---|---|
| `hybrid_tfidf.joblib` | Character TF-IDF vectorizer |
| `hybrid_classifier.joblib` | Logistic regression classifier |
| `hybrid_centroids.npy` | One normalized MiniLM centroid per intent, for out-of-scope scoring |
| `hybrid_metadata.json` | Embedding model, temperature, thresholds, metrics, versions |

## Design rules

- The model, decision policy and API stay in separate modules.
- Thresholds are derived from validation data and stored with the model, not hardcoded.
- The LLM drafts replies; it never assigns intents.
- External dependencies (LLM, vector store) sit behind thin interfaces so they can be swapped.
- Message text is never logged.
