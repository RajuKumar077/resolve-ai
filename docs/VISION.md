# ResolveAI Vision

## Statement

ResolveAI helps support agents resolve tickets faster. It understands each message, says clearly when it is unsure or the topic is not covered, drafts a reply based on approved answers, and improves from every agent correction.

## Direction

| Stage | Mode | What "accepted" means | Status |
|---|---|---|---|
| Now | **Agent copilot** | The intent is pre-filled for an agent, who always sees it | Phase 1 |
| Next | Auto-routing | The ticket is sent to a queue automatically | After Phase 3 evidence |
| Later | Auto-resolution | The customer receives a reply with no human involved | Only when measured data justifies it |

## Settings

| Setting | Choice | Configured in |
|---|---|---|
| Domain | Retail support intents (Bitext) | Training data |
| Out-of-scope test set | Banking77: realistic support messages the model was never trained on | `evaluate.py` |
| Decision results | `accepted`, `needs_review`, `out_of_scope` | `DecisionEngine` |
| Acceptance threshold | Lowest value at which ≥ 97% of accepted predictions are correct | `hybrid_metadata.json`, overridable by `RESOLVEAI_DECISION_THRESHOLD` |
| Out-of-scope threshold | Value that wrongly rejects ≤ 5% of in-scope messages | `hybrid_metadata.json`, overridable by `RESOLVEAI_OOD_THRESHOLD` |
| Top-k | 3 | `RESOLVEAI_TOP_K` |
| Model | Character TF-IDF + MiniLM embeddings → logistic regression, temperature-calibrated | `train_hybrid.py` |
| LLM | Drafts replies only, never assigns intents (Phase 2) | — |
| Language | English | — |
| Privacy | Message text is never logged | Code convention |

## Success targets

| Metric | Target |
|---|---|
| Share of accepted predictions that are correct | ≥ 97% |
| Share of in-scope messages accepted | As high as possible while meeting the 97% target |
| Banking77 messages rejected as out of scope | ≥ 90% |
| In-scope messages wrongly rejected | ≤ 5% |
| Accuracy on the hand-written set | Reported separately |
| Prediction latency (95th percentile, CPU) | < 200 ms |

These targets are starting proposals. If real data cannot meet them, the trade-off is reported in `eval_report.json` and the targets are revisited deliberately rather than hidden.

## Known limitation

Bitext is synthetic and template-generated, so validation accuracy overstates real-world performance. The hand-written evaluation set exists to measure that gap.
