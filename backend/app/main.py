
from fastapi import FastAPI

from app.api.prediction import router as prediction_router


app = FastAPI(
    title="ResolveAI",
    description="AI-powered Customer Support Intelligence Platform",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "message": "Welcome to ResolveAI",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


app.include_router(prediction_router)
