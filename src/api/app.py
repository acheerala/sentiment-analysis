"""
FastAPI application exposing sentiment analysis predictions via REST endpoints.

Endpoints:
    GET  /              → Health check
    GET  /health        → Detailed health status
    POST /predict       → Single text prediction
    POST /predict/batch → Batch predictions
    GET  /model/info    → Model metadata
"""

import time
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from configs.config import api_config
from src.utils.logger import get_logger

logger = get_logger(__name__, "api.log")

# ─── Pydantic Schemas ─────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to analyze")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text must not be blank.")
        return v.strip()

    model_config = {"json_schema_extra": {"example": {"text": "This movie was absolutely fantastic!"}}}


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=32, description="List of texts (max 32)")

    model_config = {"json_schema_extra": {"example": {"texts": ["I loved it!", "Terrible waste of time."]}}}


class SentimentResponse(BaseModel):
    label: str
    confidence: float
    positive_probability: float
    negative_probability: float


class PredictResponse(BaseModel):
    text: str
    result: SentimentResponse
    processing_time_ms: float


class BatchPredictResponse(BaseModel):
    results: list[PredictResponse]
    total_processing_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    uptime_seconds: float


# ─── App Lifecycle ────────────────────────────────────────────────────────────
_startup_time = time.time()
_predictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup."""
    global _predictor
    logger.info("Loading model for API...")
    try:
        from src.api.predictor import SentimentPredictor
        _predictor = SentimentPredictor()
        logger.info("Model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        # Don't crash; health endpoint will report degraded status
    yield
    logger.info("API shutting down.")


# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title=api_config.title,
    version=api_config.version,
    description=api_config.description,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{duration:.2f}"
    return response


# ─── Dependency ───────────────────────────────────────────────────────────────
def get_predictor():
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first."
        )
    return _predictor


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
async def root():
    return {"message": f"Welcome to the {api_config.title}", "version": api_config.version}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    return HealthResponse(
        status="healthy" if _predictor is not None else "degraded",
        model_loaded=_predictor is not None,
        uptime_seconds=round(time.time() - _startup_time, 1),
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict(
    body: PredictRequest,
    predictor=Depends(get_predictor),
):
    """Analyze sentiment for a single piece of text."""
    start = time.perf_counter()
    result = predictor.predict(body.text)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(f"predict() → {result['label']} ({elapsed:.1f}ms)")
    return PredictResponse(
        text=body.text,
        result=SentimentResponse(**result),
        processing_time_ms=round(elapsed, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Prediction"])
async def predict_batch(
    body: BatchPredictRequest,
    predictor=Depends(get_predictor),
):
    """Analyze sentiment for a batch of texts (max 32)."""
    start = time.perf_counter()
    results = predictor.predict_batch(body.texts)
    elapsed = (time.perf_counter() - start) * 1000

    responses = [
        PredictResponse(
            text=text,
            result=SentimentResponse(**result),
            processing_time_ms=round(elapsed / len(body.texts), 2),
        )
        for text, result in zip(body.texts, results)
    ]
    logger.info(f"predict_batch() → {len(body.texts)} items in {elapsed:.1f}ms")
    return BatchPredictResponse(
        results=responses,
        total_processing_time_ms=round(elapsed, 2),
    )


@app.get("/model/info", tags=["Model"])
async def model_info(predictor=Depends(get_predictor)):
    """Returns basic model metadata."""
    model = predictor.model
    return {
        "name": model.name,
        "total_parameters": model.count_params(),
        "input_shape": str(model.input_shape),
        "output_shape": str(model.output_shape),
        "layers": len(model.layers),
    }


# ─── Exception Handlers ───────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred."},
    )
