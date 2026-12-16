# Checkpoints

| # | Checkpoint | Owner | Done when |
|---|---|---|---|
| CP1 | Commit Phase 0 | Assistant | Committed on `phase-0-foundation` |
| CP2 | Vision and architecture docs | Assistant | `docs/VISION.md`, `docs/ARCHITECTURE.md` exist |
| CP3 | Three-way decision | Assistant | `out_of_scope` in the decision engine, API schema, config, tests and UI |
| CP4 | Calibration, out-of-scope detector, thresholds | Assistant | `train_hybrid.py` saves temperature, centroids and data-driven thresholds |
| CP5 | Evaluation and model card | Assistant | `evaluate.py` writes `eval_report.json` and `MODEL_CARD.md` and checks the targets |
| CP6 | Real training run | Raju (Terminal) | download → prepare → train → evaluate → pytest all succeed |
| CP7 | Push and open PRs | Raju (Terminal) | Both branches on GitHub with PRs open |

## CP6 command

From `backend/` with the virtual environment active:

```bash
python -m app.download_datasets && python -m app.prepare_datasets && python -m app.experiments.classification.train_hybrid && python -m app.experiments.evaluate && pytest
```

## CP7 commands

```bash
git push -u origin phase-0-foundation
git push -u origin phase-1-trust
```
