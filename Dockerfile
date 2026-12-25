FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
COPY src/ src/
USER 10001:10001
CMD ["python", "-m", "uvicorn", "src.spam_detector.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
