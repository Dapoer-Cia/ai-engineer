FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# Writable model cache (Hugging Face Spaces runs the container as a non-root user)
ENV HF_HOME=/tmp/huggingface

WORKDIR /workspace

# Install FFmpeg for audio conversion prior to Whisper transcription
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

COPY app/requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /workspace/requirements.txt

COPY app/ /workspace/app/

EXPOSE 8000

# Railway/Render inject $PORT; fall back to 8000 locally and on HF Spaces
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]