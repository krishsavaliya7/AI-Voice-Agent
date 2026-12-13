# Hinglish AI Voice Agent

Local Hinglish speech-to-speech prototype for banking, NBFC, and fintech conversations. The terminal client supports microphone input or a WAV sample. Telephony integration is not included.

## Architecture

```text
Terminal client (mic or WAV, 16 kHz mono)
  -> FastAPI API (audio normalization with FFmpeg)
  -> ASR: whisper.cpp + Apex Hinglish Q8 + Silero VAD
  -> LLM: llama.cpp server + Qwen3 0.6B Q4_K_M
  -> TTS: Chatterbox Turbo + Hinglish finetune + reference voice
  -> API response: transcript, reply, generated WAV
```

Docker Compose runs the API, ASR, LLM, and TTS as separate services. Models are mounted from `models/`, not copied into the images. The Python client runs on the host.

## Tech stack

- Python 3.11 service containers; FastAPI, HTTPX, and Pydantic
- Python 3.12 host client managed with `uv`, plus NumPy, sounddevice, and requests
- whisper.cpp/C++, llama.cpp, PyTorch, Chatterbox TTS, and FFmpeg
- Docker Compose; CPU configuration in `docker-compose.yml` and NVIDIA GPU overrides in `docker-compose.gpu.yml`

## Prerequisites

- Docker Desktop with the WSL 2 backend on Windows
- Python 3.12 and `uv` for the host client
- Model files downloaded into `models/`; check the required filenames below
- For GPU runs: a supported NVIDIA GPU and driver, and Docker Desktop GPU passthrough working

Check the model files:

```text
models/asr/ggml-apex-hinglish-q8_0.bin
models/asr/ggml-silero-v5.1.2.bin
models/llm/qwen3-0.6b-assistant-Q4_K_M.gguf
models/tts/t3_turbo_finetuned.safetensors
models/tts/reference.wav
```

## Set up the client (PowerShell)

Run these commands from the repository root. Create the environment once; if `.venv` already exists, skip the `uv venv` line.

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r client/requirements.txt
.venv/Scripts/python.exe -c "import numpy, sounddevice, requests; print('ok')"
```

## Run with CPU

The default Compose file configures CPU execution for ASR, LLM, and TTS.

```powershell
docker compose up --pull always --build -d
docker compose ps -a
curl.exe -s http://127.0.0.1:8000/health
```

Wait until the health response shows `status: ok` and ASR, LLM, and TTS all have `ok: true`. On first start, TTS downloads the Chatterbox base weights; allow startup to finish before sending a test turn.

## Run with NVIDIA GPU

First verify that Windows sees the NVIDIA GPU, then verify Docker can pass it into a container:

```powershell
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Build and start the GPU configuration from the repository root:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --pull always --build -d
docker compose -f docker-compose.yml -f docker-compose.gpu.yml ps -a
curl.exe -s http://127.0.0.1:8000/health
```

The GPU ASR image builds whisper.cpp with CUDA for architecture `86` (RTX 3050) using two build jobs. Its executable linker is configured to allow CUDA driver symbols that become available when the container runs with GPU access. The GPU override also selects CUDA-enabled llama.cpp and PyTorch TTS images.

Confirm GPU usage and model startup:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs --tail 60 asr
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs --tail 60 tts
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs --tail 30 llm
docker exec hinglish-voice-agent-tts-1 python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
docker exec hinglish-voice-agent-asr-1 nvidia-smi -L
```

Look for `using CUDA0 backend` in ASR logs, `loading Hinglish finetune` followed by `tts ready` in TTS logs, and a healthy LLM. TTS health may return connection refused while it downloads and initializes its base model; wait for `tts ready`, then query `/health` again.

## Test and compare CPU vs GPU

Use the same sample and command for each mode. Run one mode at a time because both configurations use the same host ports (`8000`, `9001`, `9002`, and `9003`) and the GPU stack shares VRAM between services.

CPU run:

```powershell
docker compose up --pull always --build -d
curl.exe -s http://127.0.0.1:8000/health
.venv/Scripts/python.exe client/live.py --file samples/hinglish-sample.wav --no-play
```

GPU run:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --pull always --build -d
curl.exe -s http://127.0.0.1:8000/health
.venv/Scripts/python.exe client/live.py --file samples/hinglish-sample.wav --no-play
```

For interactive microphone mode, omit `--file samples/hinglish-sample.wav`. Omit `--no-play` to play the synthesized answer. The client prints stage timings for audio decode, ASR, LLM, TTS, and total time. First-run measurements can include model downloads and initialization; wait for all services to be ready and compare subsequent runs.

### Recorded sample timings

One sample was run on the same RTX 3050 6 GB laptop GPU. These are individual runs, not a formal benchmark.

| Mode | Decode | ASR | LLM | TTS | Total |
|---|---:|---:|---:|---:|---:|
| CPU | 185 ms | 18,268 ms | 917 ms | 12,897 ms | 32,267 ms |
| GPU, warmed run | 223 ms | 958 ms | 536 ms | 10,787 ms | 12,503 ms |

The warmed GPU run was about 61% faster overall than the recorded CPU run, mainly due to faster ASR. The first GPU turn took 28,771 ms, including a 25,709 ms TTS stage; allow model warm-up and use repeat runs when comparing. GPU memory usage reached roughly 5.9 of 6 GB during testing, so concurrent GPU workloads may create memory pressure. Results vary by machine and runtime state.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Checks ASR, LLM, and TTS service availability |
| `POST` | `/turn` | Accepts `session_id` and uploaded audio; returns transcript, reply, WAV audio as base64, and stage timings |
| `POST` | `/reset` | Clears a session's conversation history |

The API listens on `http://127.0.0.1:8000`; the LLM health endpoint is `http://127.0.0.1:9002/health`.

## Troubleshooting

- **Compose cannot find its YAML files:** run commands from the repository root, where both Compose files are located.
- **Health reports TTS connection refused:** inspect TTS logs and wait until `tts ready` appears; on first start, model weights are downloaded.
- **GPU is unavailable in containers:** confirm `nvidia-smi` works on Windows and the `docker run --gpus all ... nvidia-smi` probe succeeds.
- **ASR CUDA build fails:** preserve the architecture `86`, linker flag, and reduced build job count in `services/asr/Dockerfile`; inspect the end of the build output.
- **Need to see current logs:** `docker compose logs --tail 60 asr`, `docker compose logs --tail 60 tts`, and `docker compose logs --tail 30 llm`; add both Compose files to these commands for the GPU configuration.

## Scope and safety

This is a local prototype, not a telephony deployment. Telephony, streaming speech, consent logging, eligibility-service integration, and human escalation are not implemented. The small LLM must not be treated as a source of current financial facts; connect real financial data and validation services before any real customer use.
