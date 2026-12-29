import logging

import numpy as np
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from src.spam_detector import api


class ExampleModel:
    classes_ = np.array(["safe", "scam", "spam"])

    def predict_proba(self, texts):
        return np.array([[0.2, 0.75, 0.05] if "посылку" in text else [0.5, 0.4, 0.1] for text in texts])


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json={"text": "test"}).status_code == 503
        assert client.post("/explain", json={"text": "test"}).status_code == 503


def test_prediction_and_private_logs(monkeypatch, tmp_path, caplog):
    path = tmp_path / "example.joblib"
    path.touch()
    monkeypatch.setattr(api, "MODEL_PATH", path)
    monkeypatch.setattr(api.joblib, "load", lambda _: ExampleModel())
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    with TestClient(api.app) as client:
        assert client.get("/health").json()["ready"]
        text = "Получите посылку, срочно пришлите код из SMS"
        response = client.post("/predict", json={"text": text})
        assert response.status_code == 200 and response.headers["X-Request-ID"]
        result = response.json()
        assert result["scenario"] == "Доставка" and not result["uncertain"]
        assert len(result["indicators"]) == 2
        assert sum(result["probabilities"].values()) == 1
        response = client.post("/predict", json={"text": "Подтвердите получение"})
        assert response.json()["uncertain"] and response.json()["scenario"] is None
        for value in ["", "  ", "x" * 5001, 123, None, ["text"]]:
            assert client.post("/predict", json={"text": value}).status_code == 422
        assert client.post("/predict", json={"text": "x" * 5000}).status_code == 200
        assert client.post("/predict", json={}).status_code == 422
        assert client.post("/predict", json={"text": text, "unexpected": True}).status_code == 422
        assert client.post("/explain", json={"text": "Подтвердите получение"}).status_code == 422
    assert text not in caplog.text and "пришлите код" not in caplog.text
    assert '"length": 5000' in caplog.text



def assert_documented_response(openapi, path, method, response, status):
    """Validate the actual response against the published OpenAPI schema."""
    assert response.status_code == status
    response_schema = (
        openapi["paths"][path][method]["responses"][str(status)]
        ["content"]["application/json"]["schema"]
    )
    Draft202012Validator({
        **response_schema,
        "components": openapi["components"],
    }).validate(response.json())


def test_openapi_documents_error_responses(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "missing.joblib")
    with TestClient(api.app) as client:
        spec_response = client.get("/openapi.json")
        assert spec_response.status_code == 200
        openapi = spec_response.json()

        response = client.get("/health")
        assert_documented_response(openapi, "/health", "get", response, 503)
        assert response.json() == {"ready": False, "model_version": None}

        for path in ("/predict", "/explain"):
            response = client.post(path, json={"text": "test"})
            assert_documented_response(openapi, path, "post", response, 503)
            assert response.json() == {"detail": "Модель не загружена."}

            response = client.post(path, json={"text": ""})
            assert_documented_response(openapi, path, "post", response, 422)
            assert response.json() == {"detail": "Введите от 1 до 5000 символов."}


def test_openapi_documents_ready_and_uncertain_responses(monkeypatch, tmp_path):
    path = tmp_path / "example.joblib"
    path.touch()
    monkeypatch.setattr(api, "MODEL_PATH", path)
    monkeypatch.setattr(api.joblib, "load", lambda _: ExampleModel())
    with TestClient(api.app) as client:
        openapi = client.get("/openapi.json").json()

        response = client.get("/health")
        assert_documented_response(openapi, "/health", "get", response, 200)

        text = {"text": "Подтвердите получение"}
        response = client.post("/predict", json=text)
        assert_documented_response(openapi, "/predict", "post", response, 200)
        assert response.json()["uncertain"]

        response = client.post("/explain", json=text)
        assert_documented_response(openapi, "/explain", "post", response, 422)
        assert response.json() == {"detail": "Для объяснения нужен уверенный прогноз."}
