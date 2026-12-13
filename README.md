# Hinglish AI Voice Agent

Local voice agent for banks, NBFCs and fintechs. Speak Hinglish into the mic; the agent transcribes, replies, and answers in speech — all running on your machine. No telephony, no cloud.

## Pipeline

```
client/live.py (mic)  --POST /turn (WAV)-->  services/api (FastAPI)
      |--> asr:   whisper.cpp + Silero VAD
      |--> llm:   llama.cpp server + Qwen3 0.6B
      |--> tts:   Chatterbox Turbo Hinglish
```

## Quick start

```bash
# 1. Get models (~2.9 GB)
bash scripts/download-models.sh

# 2. Configure
cp .env.example .env

# 3. Start stack (GPU)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d

# CPU only
docker compose up --build -d

# 4. Health check
curl http://127.0.0.1:8000/health

# 5. Run the terminal client
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r client/requirements.txt
.venv/Scripts/python.exe client/live.py
```

See `PLAN.md` for the full plan. See `services/api/main.py` to change the system prompt.

## API

| Method | Path | Body | Returns |
|--------|------|------|---------|
| GET | `/health` | — | state of asr, llm, tts |
| POST | `/turn` | `session_id`, file `audio` | `{transcript, reply, audio_wav_b64, timings_ms}` |
| POST | `/reset` | `session_id` | clears history |
