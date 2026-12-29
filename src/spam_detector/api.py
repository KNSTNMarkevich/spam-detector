"""Local inference service. Load a trusted model once at startup."""

from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import joblib

from src.spam_detector.contracts import (
    Contribution, ErrorResponse, Explanation, Health, Prediction, PredictionRequest,
)
from src.spam_detector.rules import detect_indicators, detect_scenario


MODEL_VERSION = os.getenv("SPAM_MODEL", "ensemble-v2")
CONFIDENCE_THRESHOLD = 0.60
if MODEL_VERSION not in {"baseline-v1", "ensemble-v1", "ensemble-v2"}:
    raise ValueError("SPAM_MODEL must be baseline-v1, ensemble-v1 or ensemble-v2")
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / f"{MODEL_VERSION}.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH) if MODEL_PATH.is_file() else None
    yield


app = FastAPI(
    title="Spam Detector",
    description="Локальная классификация сообщений и объяснение прогнозов модели.",
    lifespan=lifespan,
)
logger = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def log_request(request: Request, call_next):
    """Log the outcome without storing the message or its fragments."""
    identifier = uuid4().hex
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = identifier
        return response
    finally:
        event = {
            "request_id": identifier, "endpoint": request.url.path if request.url.path in
            {"/predict", "/explain", "/health"} else "other", "status": status,
            "model_version": MODEL_VERSION, "elapsed_ms": round((perf_counter() - start) * 1000, 2),
            "length": getattr(request.state, "length", None),
            "label": getattr(request.state, "label", None),
            "uncertain": getattr(request.state, "uncertain", None),
        }
        logger.info(json.dumps(event))


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, error: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": "Введите от 1 до 5000 символов."})


@app.get(
    "/health",
    response_model=Health,
    summary="Проверить готовность сервиса",
    description="Проверяет наличие загруженной модели и возвращает её версию.",
    responses={
        200: {
            "description": "Сервис готов к обработке запросов.",
            "content": {"application/json": {
                "example": {"ready": True, "model_version": "ensemble-v2"}
            }},
        },
        503: {
            "model": Health,
            "description": "Модель не загружена, сервис не готов.",
            "content": {"application/json": {
                "example": {"ready": False, "model_version": None}
            }},
        },
    },
)
def health(request: Request, response: Response) -> Health:
    if request.app.state.model is None:
        response.status_code = 503
        return Health(ready=False)
    return Health(ready=True, model_version=MODEL_PATH.stem)


@app.post(
    "/predict",
    response_model=Prediction,
    summary="Классифицировать сообщение",
    description=(
        "Возвращает класс, оценку уверенности и вероятности трёх классов. "
        "При уверенности ниже 0,60 результат отмечается как неопределённый."
    ),
    responses={
        200: {
            "description": "Прогноз сформирован.",
            "content": {"application/json": {"example": {
                "label": "scam",
                "confidence": 0.80,
                "probabilities": {"safe": 0.15, "scam": 0.80, "spam": 0.05},
                "uncertain": False,
                "scenario": "Доставка",
                "indicators": [
                    {"name": "Запрос кода", "fragment": "пришлите код"},
                    {"name": "Срочность", "fragment": "срочно"},
                ],
                "model_version": "ensemble-v2",
                "elapsed_ms": 30.0,
            }}},
        },
        422: {
            "model": ErrorResponse,
            "description": "Некорректные входные данные.",
            "content": {"application/json": {
                "example": {"detail": "Введите от 1 до 5000 символов."}
            }},
        },
        503: {
            "model": ErrorResponse,
            "description": "Модель не загружена.",
            "content": {"application/json": {
                "example": {"detail": "Модель не загружена."}
            }},
        },
    },
)
def predict(payload: PredictionRequest, request: Request) -> Prediction:
    request.state.length = len(payload.text)
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена.")
    start = perf_counter()
    probabilities = model.predict_proba([payload.text])[0]
    best = probabilities.argmax()
    confidence = float(probabilities[best])
    label = model.classes_[best]
    uncertain = confidence < CONFIDENCE_THRESHOLD
    request.state.label = label
    request.state.uncertain = uncertain
    scenario = detect_scenario(payload.text) if label == "scam" and not uncertain else None
    return Prediction(
        label=label, confidence=confidence, uncertain=uncertain,
        probabilities=dict(zip(model.classes_.tolist(), probabilities.tolist())),
        scenario=scenario, indicators=detect_indicators(payload.text), model_version=MODEL_PATH.stem,
        elapsed_ms=round((perf_counter() - start) * 1000, 2),
    )


@app.post(
    "/explain",
    response_model=Explanation,
    summary="Объяснить прогноз",
    description=(
        "Возвращает локальные оценки влияния слов по методу LIME "
        "для уверенного прогноза."
    ),
    responses={
        200: {
            "description": "Объяснение сформировано.",
            "content": {"application/json": {"example": {
                "label": "scam",
                "contributions": [
                    {"fragment": "срочно", "weight": 0.257},
                    {"fragment": "код", "weight": 0.159},
                ],
                "elapsed_ms": 175.0,
                "model_version": "ensemble-v2",
            }}},
        },
        422: {
            "model": ErrorResponse,
            "description": "Некорректный ввод или невозможно объяснить прогноз.",
            "content": {"application/json": {"examples": {
                "invalid_input": {
                    "summary": "Некорректные входные данные",
                    "value": {"detail": "Введите от 1 до 5000 символов."},
                },
                "uncertain": {
                    "summary": "Недостаточная уверенность",
                    "value": {"detail": "Для объяснения нужен уверенный прогноз."},
                },
                "no_words": {
                    "summary": "Отсутствие слов",
                    "value": {"detail": "В сообщении нет слов для объяснения."},
                },
            }}},
        },
        503: {
            "model": ErrorResponse,
            "description": "Модель не загружена.",
            "content": {"application/json": {
                "example": {"detail": "Модель не загружена."}
            }},
        },
    },
)
def explain(payload: PredictionRequest, request: Request) -> Explanation:
    from lime.lime_text import LimeTextExplainer

    request.state.length = len(payload.text)
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена.")
    start = perf_counter()
    scores = model.predict_proba([payload.text])[0]
    best = int(scores.argmax())
    request.state.label = model.classes_[best]
    request.state.uncertain = bool(scores[best] < CONFIDENCE_THRESHOLD)
    if scores[best] < CONFIDENCE_THRESHOLD:
        raise HTTPException(status_code=422, detail="Для объяснения нужен уверенный прогноз.")
    if not any(char.isalnum() for char in payload.text):
        raise HTTPException(status_code=422, detail="В сообщении нет слов для объяснения.")
    explainer = LimeTextExplainer(class_names=model.classes_.tolist(), random_state=42)
    explanation = explainer.explain_instance(
        payload.text, model.predict_proba, labels=(best,), num_features=8, num_samples=300
    )
    return Explanation(
        label=model.classes_[best], model_version=MODEL_PATH.stem,
        contributions=[Contribution(fragment=word, weight=weight)
                       for word, weight in explanation.as_list(label=best)],
        elapsed_ms=round((perf_counter() - start) * 1000, 2),
    )
