# Backend

See the root [`README.md`](../README.md) for setup, configuration, API reference, status and what's left.

Quick reference (from this folder, with `.venv` active):

```bash
pip install -r requirements-dev.txt
python -m app.download_datasets && python -m app.prepare_datasets
python -m app.experiments.classification.train_hybrid && python -m app.experiments.evaluate
uvicorn app.main:app --reload
ruff check app tests alembic/env.py && pytest
```
