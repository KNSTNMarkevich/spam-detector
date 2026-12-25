"""Streamlit form for the local classification service."""

import os

import requests
import streamlit as st

from src.spam_detector.contracts import Explanation, Prediction


API_URL = os.getenv("SPAM_API_URL", "http://127.0.0.1:8000").rstrip("/")
LABELS = {"safe": "Обычное сообщение", "spam": "Спам", "scam": "Мошенничество"}


def request_result(path: str, text: str):
    try:
        response = requests.post(f"{API_URL}/{path}", json={"text": text}, timeout=10)
        if response.status_code in (422, 503):
            st.error(response.json()["detail"])
            return
        response.raise_for_status()
        schema = Prediction if path == "predict" else Explanation
        return schema.model_validate(response.json())
    except (requests.RequestException, ValueError, KeyError):
        st.error("Сервис проверки недоступен. Повторите попытку.")
        return


def display_result(result: Prediction) -> None:
    verdict = "Недостаточно уверенности" if result.uncertain else LABELS[result.label]
    st.subheader(verdict)
    st.write(f"Оценка модели · {result.confidence:.1%}")
    for label, score in result.probabilities.items():
        st.progress(score, text=f"{LABELS[label]} · {score:.1%}")
    if result.label == "scam" and not result.uncertain:
        st.write(result.scenario or "Сценарий не определён")
    if result.indicators:
        st.write("Признаки в тексте")
        for item in result.indicators:
            st.text(f"{item.name} · {item.fragment}")
    st.caption(f"{result.model_version} · {result.elapsed_ms:.0f} мс")
    if not result.uncertain and st.button("Объяснить прогноз"):
        with st.spinner("Анализируем влияние слов…"):
            explanation = request_result("explain", st.session_state.checked_text)
        if explanation:
            st.session_state.explanation = explanation
    if explanation := st.session_state.get("explanation"):
        st.write("Влияние слов на оценку класса")
        for item in explanation.contributions:
            st.text(f"{item.fragment}  {item.weight:+.3f}")
        st.caption("Положительные значения повышают оценку класса, отрицательные снижают её.")


st.set_page_config(page_title="Проверка сообщения")
st.title("Проверка сообщения")
with st.form("message"):
    message = st.text_area("Текст на русском или английском", height=180)
    submitted = st.form_submit_button("Проверить", type="primary")
if submitted:
    st.session_state.pop("prediction", None)
    st.session_state.pop("explanation", None)
    st.session_state.pop("checked_text", None)
    if not 1 <= len(message.strip()) <= 5000:
        st.warning("Введите от 1 до 5000 символов.")
    else:
        with st.spinner("Проверяем сообщение…"):
            prediction = request_result("predict", message)
        if prediction:
            st.session_state.checked_text = message
            st.session_state.prediction = prediction
if prediction := st.session_state.get("prediction"):
    display_result(prediction)
