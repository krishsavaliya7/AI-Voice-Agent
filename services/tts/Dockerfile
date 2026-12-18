# Chatterbox Turbo (Hindi/Hinglish finetuned) TTS server
# Base model: ResembleAI/chatterbox-turbo (MIT)
# Finetune:   ketav/chatterbox-turbo-hinglish (MIT) -> mounted from models/tts
# The base image already carries torch 2.6.0, which is the version the pinned
# requirements ask for. Keep the two in step or pip downloads torch again (766 MB).
# Override this arg for a CPU-only image (see docker-compose.yml).
ARG BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
FROM ${BASE_IMAGE}
ARG PIP_EXTRA_INDEX_URL=""

RUN apt-get update && apt-get install -y --no-install-recommends \
      libsndfile1 ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir ${PIP_EXTRA_INDEX_URL:+--extra-index-url=$PIP_EXTRA_INDEX_URL} \
      -r /app/requirements.txt

COPY server.py audio.py /app/

EXPOSE 8080
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
