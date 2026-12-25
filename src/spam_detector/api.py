"""Local inference service. Load a trusted model once at startup."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import joblib

from src.spam_detector.contracts import Health, Prediction, PredictionRequest


MODEL_VERSION = os.getenv("SPAM_MODEL", "baseline-v1")
if MODEL_VERSION not in {"baseline-v1", "ensemble-v1", "ensemble-v2"}:
    raise ValueError("SPAM_MODEL must be baseline-v1, ensemble-v1 or ensemble-v2")
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / f"{MODEL_VERSION}.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH) if MODEL_PATH.is_file() else None
    yield


app = FastAPI(title="Spam Detector", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, error: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": "Введите от 1 до 5000 символов."})


@app.get("/health", response_model=Health)
def health(request: Request, response: Response) -> Health:
    if request.app.state.model is None:
        response.status_code = 503
        return Health(ready=False)
    return Health(ready=True, model_version=MODEL_PATH.stem)


@app.post("/predict", response_model=Prediction)
def predict(payload: PredictionRequest, request: Request) -> Prediction:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена.")
    start = perf_counter()
    probabilities = model.predict_proba([payload.text])[0]
    best = probabilities.argmax()
    confidence = float(probabilities[best])
    return Prediction(
        label=model.classes_[best], confidence=confidence,
        uncertain=confidence < 0.6, model_version=MODEL_PATH.stem,
        elapsed_ms=round((perf_counter() - start) * 1000, 2),
    )
