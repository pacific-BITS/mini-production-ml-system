"""FastAPI service.  Run:  uvicorn src.serving.app:app --port 8000

Endpoints: GET /health, POST /predict, POST /predict_batch, GET /metrics
"""
import logging
import threading
import time
from collections import deque

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .predictor import ChurnPredictor
from .schemas import (
    BatchRequest,
    BatchResponse,
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("churn-api")

app = FastAPI(title="Credit-card churn scoring service", version="1.0.0")
predictor = ChurnPredictor()


class RuntimeMetrics:
    """In-process request metrics exposed on /metrics (scrape or poll for alerting)."""

    def __init__(self, window: int = 10_000):
        self.lat = deque(maxlen=window)
        self.requests = 0
        self.errors_4xx = 0
        self.errors_5xx = 0
        self.fallbacks = 0
        self.lock = threading.Lock()

    def record(self, ms: float, status: int) -> None:
        with self.lock:
            self.requests += 1
            self.lat.append(ms)
            if 400 <= status < 500:
                self.errors_4xx += 1
            elif status >= 500:
                self.errors_5xx += 1

    def snapshot(self) -> dict:
        with self.lock:
            lat = np.array(self.lat) if self.lat else np.array([0.0])
            return {
                "requests": self.requests,
                "errors_4xx": self.errors_4xx,
                "errors_5xx": self.errors_5xx,
                "fallback_predictions": self.fallbacks,
                "latency_ms": {f"p{q}": float(np.percentile(lat, q)) for q in (50, 95, 99)},
            }


METRICS = RuntimeMetrics()


@app.middleware("http")
async def timing_middleware(request, call_next):
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        logger.exception("unhandled error on %s", request.url.path)
        METRICS.record((time.perf_counter() - t0) * 1000, 500)
        return JSONResponse({"detail": "internal error"}, status_code=500)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.2f}"
    METRICS.record(ms, response.status_code)
    return response


def _score(records: list[CustomerFeatures]) -> list[PredictionResponse]:
    frame = pd.DataFrame([r.model_dump(exclude={"clientnum"}) for r in records])
    res = predictor.predict(frame)
    if bool(res["fallback_used"].iloc[0]):
        METRICS.fallbacks += len(records)
    return [
        PredictionResponse(
            clientnum=rec.clientnum,
            churn_score=float(row.churn_score),
            churn_flag=bool(row.churn_flag),
            threshold=predictor.threshold,
            fallback_used=bool(row.fallback_used),
            model_version=predictor.model_version,
            warnings=list(row.warnings),
        )
        for rec, row in zip(records, res.itertuples())
    ]


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if predictor.loaded else "degraded",
        model_loaded=predictor.loaded,
        model_version=predictor.model_version,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(record: CustomerFeatures):
    return _score([record])[0]


@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    return BatchResponse(predictions=_score(req.records))


@app.get("/metrics")
def metrics():
    return METRICS.snapshot()
