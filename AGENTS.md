# AGENTS.md — rules for AI coding agents (Codex, Claude, Copilot)

Read `README.md` first, especially **Status by phase** and **What's left**. Pick the highest-priority unchecked item.

## Ground truth

- **Nothing has been verified on real data.** Do not claim a feature "works" unless you ran it. Report what you executed and what you did not.
- Status labels in the README mean: ✅ verified · 🧪 unit-tested with stubs only · 📝 written, not executed. When you verify something, update its label and tick the checkbox in **What's left** in the same change.

## Setup

```bash
cd backend && python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt
cd ../frontend && npm ci
```

## Before every commit

```bash
cd backend && ruff check app tests alembic/env.py && pytest
cd ../frontend && npx tsc -b && npx eslint src && npm run build
```

All must pass. Current baseline: **66 passed, 3 skipped**. The 3 skips are expected until a model is trained.

## Architecture rules

1. The classifier assigns intents; the LLM only drafts replies.
2. Thresholds come from `hybrid_metadata.json` (written by `train_hybrid.py`). Never hardcode new thresholds; targets live in `app/ml/thresholds.py`.
3. Redact message text with `app.security.pii.redact` before sending it to an LLM or storing it. Never log message text.
4. External services are optional. The app must start and serve `/predict` with no LLM, no Postgres, no MLflow, no tracing.
5. All settings go in `app/core/config.py` as `RESOLVEAI_*` and are documented in `backend/.env.example`. Secrets default to empty; templates use `__REPLACE_...` placeholders, which `Settings` treats as unset.
6. Keep business logic in `app/services/`, HTTP in `app/api/`, ML math in `app/ml/`. Services take dependencies via constructors so tests can inject stubs.
7. Schema changes need an Alembic migration in `backend/alembic/versions/` (`alembic revision --autogenerate`). Verify `upgrade head` and `downgrade base` on SQLite.

## Testing rules

- New code needs stub-based tests that run with no model, network, LLM or DB server. Reuse `StubIntentService` (`tests/conftest.py`) and `StubLLM` / `make_copilot` (`tests/test_copilot.py`).
- Anything that needs a trained model must use the `requires_model` marker.
- Do not weaken a target or delete a test to make CI pass. If a target is genuinely unreachable, report the trade-off from `eval_report.json` and leave the decision to a human.

## Do not

- Commit `.env`, model artifacts (`app/models/`), datasets (`data/raw`, `data/processed`), `*.db`, or `mlruns/`.
- Add LangChain or other heavy frameworks for things the thin interfaces already cover.
- Use an LLM for intent classification.
- Mark a README item as verified without running it.
