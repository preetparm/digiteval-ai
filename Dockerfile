FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    U2NET_HOME=/models/u2net \
    WHISPER_MODEL_DIR=/models/whisper-medium \
    KOKORO_MODEL_PATH=/models/kokoro/kokoro-v1.0.int8.onnx \
    KOKORO_VOICES_PATH=/models/kokoro/voices-v1.0.bin \
    OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    espeak-ng \
    libgomp1 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY download_models.py ./
RUN python download_models.py

COPY app.py ./
RUN useradd -m appuser && chown -R appuser:appuser /app /models
USER appuser

EXPOSE 8080
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]