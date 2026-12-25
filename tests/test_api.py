import logging

import numpy as np
from fastapi.testclient import TestClient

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
