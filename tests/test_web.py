"""Regression test for stale UI results when the prediction API fails."""

from pathlib import Path
from unittest.mock import Mock

import requests
from streamlit.testing.v1 import AppTest


def successful_response(payload):
    response = Mock(spec=requests.Response)
    response.status_code = 200
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def test_api_failure_clears_previous_result(monkeypatch):
    api_url = "http://test.invalid"

    first_message = "Получите посылку, срочно пришлите код из SMS."
    second_message = "Привет! Встретимся завтра?"

    prediction = {
        "label": "scam",
        "confidence": 0.80,
        "probabilities": {
            "safe": 0.15,
            "scam": 0.80,
            "spam": 0.05,
        },
        "uncertain": False,
        "scenario": "Доставка",
        "indicators": [
            {"name": "Срочность", "fragment": "срочно"}
        ],
        "model_version": "ensemble-v2",
        "elapsed_ms": 12.0,
    }

    explanation = {
        "label": "scam",
        "contributions": [
            {"fragment": "срочно", "weight": 0.257}
        ],
        "model_version": "ensemble-v2",
        "elapsed_ms": 20.0,
    }

    post = Mock(side_effect=[
        successful_response(prediction),
        successful_response(explanation),
        requests.ConnectionError("API unavailable"),
    ])

    monkeypatch.setenv("SPAM_API_URL", api_url)
    monkeypatch.setattr(requests, "post", post)

    web_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "spam_detector"
        / "web.py"
    )

    app = AppTest.from_file(str(web_path), default_timeout=15).run()
    assert not app.exception

    # First successful prediction.
    app.text_area[0].set_value(first_message)
    next(
        button for button in app.button
        if button.label == "Проверить"
    ).click().run()

    assert not app.exception
    assert not app.error
    assert app.subheader[0].value == "Мошенничество"

    # Request and verify the explanation.
    next(
        button for button in app.button
        if button.label == "Объяснить прогноз"
    ).click().run()

    assert not app.exception
    assert not app.error

    assert any(
        "Влияние слов на оценку класса" in item.value
        for item in app.markdown
    )
    assert any(
        "срочно" in item.value and "+0.257" in item.value
        for item in app.text
    )

    # Submit a new message while the API is unavailable.
    app.text_area[0].set_value(second_message)
    next(
        button for button in app.button
        if button.label == "Проверить"
    ).click().run()

    assert not app.exception
    assert len(app.error) == 1
    assert app.error[0].value == (
        "Сервис проверки недоступен. Повторите попытку."
    )

    # Previous prediction and explanation must disappear.
    assert not app.subheader
    assert not app.text

    assert not any(
        "Влияние слов на оценку класса" in item.value
        or "Оценка модели" in item.value
        for item in app.markdown
    )

    assert "Объяснить прогноз" not in [
        button.label for button in app.button
    ]

    # Verify the actual sequence and contents of API requests.
    actual_requests = [
        (request.args[0], request.kwargs["json"])
        for request in post.call_args_list
    ]

    assert actual_requests == [
        (f"{api_url}/predict", {"text": first_message}),
        (f"{api_url}/explain", {"text": first_message}),
        (f"{api_url}/predict", {"text": second_message}),
    ]