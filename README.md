# Hinglish AI Voice Agent

Local Hinglish speech-to-speech prototype for banking, NBFC, and fintech conversations. The terminal client takes microphone input or an audio/video file. Telephony is not included.

## Quick start (Windows)

1. Install Docker Desktop (WSL 2 backend) and [uv](https://docs.astral.sh/uv/). For GPU use, install the NVIDIA driver.
2. Open PowerShell in the project folder and run setup once. It creates `.env` and `.venv`, downloads and verifies the models, builds the images, and runs a check. Add `-Gpu` for GPU:

```powershell
.\scripts\setup.ps1
```

3. Start the services and wait for `ALL SERVICES READY`:

```powershell
.\start.ps1
```

4. Test with a sample clip:

```powershell
python client/live.py --file samples/sample-6.mp4 --no-play
```

If a step fails, the terminal prints a `Fix:` command. Run it, then rerun the same script.

## Architecture

```text
Terminal client (mic or file, 16 kHz mono)
  -> FastAPI API (FFmpeg normalization)
  -> ASR: whisper.cpp + Apex Hinglish Q8 + Silero VAD
  -> LLM: llama.cpp server + Qwen3 4B Instruct 2507 Q4_K_M
  -> TTS: Chatterbox Turbo + Hinglish finetune + reference voice
  -> transcript, reply, WAV
```

Docker Compose runs the API, ASR, LLM, and TTS as separate services. Models are mounted from `models/`, not baked into images. CPU config is `docker-compose.yml`; NVIDIA overrides are `docker-compose.gpu.yml`.

## Prerequisites

- Docker Desktop with the WSL 2 backend
- Python 3.12 and `uv` on the host. Only the client uses host Python. Python 3.11 exists only inside the `api` and `tts` containers, so no separate 3.11 environment is needed.
- GPU runs: NVIDIA driver and Docker GPU passthrough

One-time setup creates `.env` and `.venv`, downloads and SHA-256 verifies the models, builds the images, and runs the check below. Add `-Gpu` for GPU runs, `-AllModels` to also fetch the 0.6B rollback model, `-SkipBuild` to skip the image build, `-Rebuild` to rebuild images that already exist. Images that already exist are not rebuilt:

```powershell
.\scripts\setup.ps1
```

Check Docker, GPU, `.venv`, model files, and ports at any time. Add `-Hash` to verify model SHA-256 and `-Gpu` for GPU runs:

```powershell
.\scripts\check.ps1
```

## Run

```powershell
.\start.ps1        # CPU
.\start.ps1 -Gpu   # GPU ASR and LLM, CPU TTS
```

The helper builds the stack, waits for API, ASR, LLM, and TTS health, then prints `ALL SERVICES READY`. First start downloads TTS base weights and can take several minutes (default wait 15 minutes; change with `-TimeoutSeconds`). Run one mode at a time: both use ports 8000 and 9001-9003.

TTS stays on CPU in GPU mode because the CUDA TTS container was killed (exit code 137) on a 6 GB GPU.

## Test

```powershell
python client/live.py --file samples/sample-6.mp4 --no-play
```

Omit `--file` for microphone mode and `--no-play` to hear the reply. The client prints stage timings. Use a new `--session` value per unrelated question, or earlier turns carry over. Input must be readable by FFmpeg.

## Configuration

Copy `.env.example` to `.env`, change what you need, and restart the stack.

| Variable | Default | Purpose |
|---|---|---|
| `ASR_LANGUAGE` | `auto` | `hi` clipped some clips to `on.` in a small informal test |
| `LLM_MODEL_FILE` | `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | GGUF in `models/llm`; `qwen3-0.6b-assistant-Q4_K_M.gguf` rolls back |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature |
| `LLM_MAX_TOKENS` | `160` | Lower values shorten replies and speed up TTS |
| `LLM_CTX` | `4096` | LLM context size |

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | ASR, LLM, and TTS availability |
| `POST` | `/turn` | `session_id` + audio; returns transcript, reply, base64 WAV, stage timings |
| `POST` | `/reset` | Clears a session's history |

The API listens on `http://127.0.0.1:8000`.

## Sample media

`samples/` holds Hinglish test clips. `hinglish-sample.wav` is an 8.28 s, 16 kHz mono recording from the `dianavdavidson/MUCS-Hinglish` test corpus, segment `103085_w5Jyq3XMbb3WwiKQ_0000` (MUCS 2021 Hindi-English code-switched corpus), licensed CC BY 4.0. Credit that source and keep its license attribution if you redistribute it. It is a software tutorial, not a banking query, so a generic reply is expected. Transcript:

```text
लिबर ऑफिस impress में एक प्रस्तुति document बनाना और बुनियादी formatting के इस spoken tutorial में आपका स्वागत है
```

## Troubleshooting

- **Compose cannot find its YAML files:** run commands from the repository root.
- **TTS connection refused:** wait for `tts ready` in `docker compose logs tts`; first start downloads weights.
- **GPU unavailable in containers:** run `.\scripts\check.ps1 -Gpu`.
- **CPU ASR says `libcuda.so.1` is missing:** start without `docker-compose.gpu.yml` (use `.\start.ps1`).
- **GPU ASR CUDA build fails:** keep the architecture `86`, linker flag, and reduced build jobs in `services/asr/Dockerfile`.

## Scope and safety

Local prototype only. Telephony, streaming speech, consent logging, eligibility-service integration, and human escalation are not implemented. The LLM is not a source of current financial facts and must not give rates, fees, or eligibility. Connect real data and validation before any customer use.
