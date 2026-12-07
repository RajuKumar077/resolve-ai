# ResolveAI

ResolveAI is an AI customer support intelligence project. Its current working slice classifies support messages into intents and uses prediction confidence to decide whether the result can be accepted automatically or should be reviewed by a person.

The longer-term goal is a support-facing platform for understanding customer conversations and assisting support teams. The current repository is an early engineering prototype: the model and prediction API exist, while the frontend is still a static mockup and integrations such as persistence, retrieval, and LLM-assisted workflows are future work.

## Current status

### Implemented

- Dataset inspection, cleaning, validation, and preparation scripts for Bitext customer support data and Banking77.
- Classification experiments using character TF-IDF features and sentence embeddings, with a saved hybrid classifier.
- Evaluation outputs, including error analysis, confidence analysis, and selective-classification reports.
- A FastAPI backend with a prediction request/response schema, intent service, confidence threshold decision engine, and `POST /api/v1/predict` endpoint.
- A React 19, TypeScript, and Vite frontend scaffold with an initial static dashboard screen.

### In progress / not yet integrated

- Backend import resolution is explicit: set `PYTHONPATH=backend` (commands below) so the backend package is selected. The unused top-level `app/` folder contains no Python source files now.
- Automated API tests are present and should be run from a documented environment after import behavior is settled.
- The frontend does not yet call the prediction API; its displayed dashboard metrics are sample UI content.
- PostgreSQL, support ticket ingestion, authentication, LLM integrations, RAG, agent workflows, monitoring, and deployment are not implemented yet.

## Prediction flow

```text
Customer message
       |
       v
FastAPI request validation
       |
       v
Intent service: TF-IDF + sentence embedding features
       |
       v
Hybrid classifier: intent and ranked probabilities
       |
       v
Decision engine: confidence threshold
       |
       v
Prediction response: accepted or needs_review
```

The threshold is currently configured in `backend/app/services/decision_engine.py` (default `0.70`). It is a prototype operating point and should be selected using evaluation data and the intended cost of incorrect automatic decisions before production use.

## Repository layout

```text
.
├── app/                         # Top-level app package; overlaps backend/app and needs clarification/removal
├── backend/
│   ├── app/
│   │   ├── api/                 # FastAPI routes
│   │   ├── experiments/         # Training and evaluation analysis scripts
│   │   ├── models/              # Model code and saved classifier artifacts
│   │   ├── schemas/             # API request and response models
│   │   └── services/            # Intent prediction and decision logic
│   ├── tests/                   # API tests
│   ├── test_*.py                # Service, schema, and decision-engine checks
│   ├── requirements.txt
│   └── README.md
├── data/
│   ├── raw/                     # Source datasets (local, ignored by Git)
│   ├── processed/               # Prepared datasets and evaluation outputs (ignored)
│   └── synthetic/               # Space for generated data (ignored)
├── docs/                        # Project documentation
├── frontend/                    # React, TypeScript, and Vite app
├── notebooks/                   # Exploratory notebooks
└── README.md
```

Large datasets and model artifacts are local development assets and are excluded from Git. A fresh checkout may need the datasets and trained model files restored or regenerated before model-backed predictions can run.

## Technology

- **Backend:** Python, FastAPI, Pydantic
- **Intent model:** scikit-learn, TF-IDF, sentence-transformers
- **Frontend:** React, TypeScript, Vite, Tailwind CSS
- **Data and evaluation:** pandas, CSV datasets, pytest

Ollama, Gemini, LangChain/LangGraph, LangSmith, PostgreSQL, and deployment tooling are ideas in the product direction, not current integrations.

## Local development

### Backend

The backend dependencies are listed in `backend/requirements.txt`. Backend code lives in `backend/app/`. From the repository root, set `PYTHONPATH=backend` so Python resolves that package explicitly.

In PowerShell:

```powershell
$env:PYTHONPATH = "backend"
backend\.venv\Scripts\Activate.ps1
```

If the virtual environment has not been created, create it inside `backend/` and install dependencies:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd ..
$env:PYTHONPATH = "backend"
```

Run the API from the repository root:

```powershell
uvicorn app.main:app --reload --app-dir backend
```

The API root is `/`, health check is `/health`, and interactive API documentation is available at `/docs`. The prediction endpoint is `POST /api/v1/predict` with JSON such as:

```json
{"message": "I want to cancel my purchase"}
```

Run backend checks from the repository root:

```powershell
pytest --rootdir=backend backend
```

Predictions load artifacts from `backend/app/models/saved/` and initialize the configured sentence-transformers model. Both the local model artifacts and any required embedding model files must be available for inference.

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

The frontend is not yet wired to the backend API.

## Near-term roadmap

1. Keep backend startup/imports predictable and package the model artifacts for deployment.
2. Run and repair the API and service checks; document a repeatable local setup.
3. Verify model loading, prediction behavior, and confidence routing against evaluation data.
4. Connect the frontend to the prediction API and replace sample dashboard values with real results.
5. Define support-data, privacy, and persistence requirements before adding storage or integrations.
6. Add LLM/RAG or operational workflows only behind clear evaluation, review, and safety boundaries.

## Project principles

- Keep model inference, API handling, and decision logic in separate modules.
- Treat confidence-based acceptance as a policy that needs measured validation, not as a guarantee of correctness.
- Keep secrets and local environment configuration out of source control; use `.env` files locally and provide examples without credentials.
- Build incrementally, with each component's purpose and data flow understood and explainable.
