"""Streamlit form for the local classification service."""

import os

import requests
import streamlit as st

from src.spam_detector.contracts import Prediction


API_URL = os.getenv("SPAM_API_URL", "http://127.0.0.1:8000").rstrip("/")
LABELS = {"safe": "Обычное сообщение", "spam": "Спам", "scam": "Мошенничество"}


def check(text: str) -> None:
    if not 1 <= len(text.strip()) <= 5000:
        st.warning("Введите от 1 до 5000 символов.")
        return
    try:
        response = requests.post(f"{API_URL}/predict", json={"text": text}, timeout=10)
        if response.status_code in (422, 503):
            st.error(response.json()["detail"])
            return
        response.raise_for_status()
        result = Prediction.model_validate(response.json())
    except (requests.RequestException, ValueError, KeyError):
        st.error("Сервис проверки недоступен. Повторите попытку.")
        return
    verdict = "Недостаточно уверенности" if result.uncertain else LABELS[result.label]
    st.subheader(verdict)
    st.write(f"Оценка модели · {result.confidence:.1%}")
    if result.label == "scam" and not result.uncertain:
        st.write(result.scenario or "Сценарий не определён")
    st.caption(f"{result.model_version} · {result.elapsed_ms:.0f} мс")


st.set_page_config(page_title="Проверка сообщения")
st.title("Проверка сообщения")
with st.form("message"):
    message = st.text_area("Текст на русском или английском", height=180)
    submitted = st.form_submit_button("Проверить", type="primary")
if submitted:
    check(message)
