FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/best_milestone2.onnx \
    CONFIDENCE_TAU=0.70 \
    REVIEW_DIR=/app/review_queue

COPY requirements-edge.txt .
RUN pip install --no-cache-dir -r requirements-edge.txt

COPY captures/src/ captures/src/
COPY captures/app/ captures/app/
COPY Colab/milestone3/best_milestone2.onnx /app/models/best_milestone2.onnx

EXPOSE 8000

CMD ["uvicorn", "captures.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
