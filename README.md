# Hinglish AI Voice Agent

Local Hinglish speech-to-speech prototype for banking, NBFC, and fintech conversations. The terminal client supports microphone input or a WAV sample. Telephony integration is not included.

## Architecture

```text
Terminal client (mic or WAV, 16 kHz mono)
  -> FastAPI API (audio normalization with FFmpeg)
  -> ASR: whisper.cpp + Apex Hinglish Q8 + Silero VAD
  -> LLM: llama.cpp server + Qwen3 4B Instruct 2507 Q4_K_M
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
models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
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

The client automatically detects missing imports when invoked with system `python`: it creates `.venv` with Python 3.12 if needed, installs `client/requirements.txt` using `uv`, and relaunches itself inside the project venv. You can run `python client/live.py ...` directly from the repository root. The explicit alternative is `.venv/Scripts/python.exe client/live.py ...`.

## Run with CPU

The default Compose file configures CPU execution for ASR, LLM, and TTS.

Use the startup helper from the repository root. It builds and starts the CPU stack, polls API plus ASR/LLM/TTS health, and prints `ALL SERVICES READY` only when every service reports ready:

```powershell
.\start.ps1
```

On first start, TTS downloads the Chatterbox base weights, so startup can take several minutes. The helper waits up to 15 minutes by default. To change the wait limit, use `.\start.ps1 -TimeoutSeconds 1200`.

## Run with NVIDIA GPU

First verify that Windows sees the NVIDIA GPU, then verify Docker can pass it into a container:

```powershell
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Build and start the hybrid GPU configuration from the repository root. The helper waits for ASR, LLM, TTS, and API health and then prints `ALL SERVICES READY`:

```powershell
.\start.ps1 -Gpu
```

The CPU and GPU ASR/TTS images use distinct local image tags (`hinglish-voice-agent-asr:cpu` / `hinglish-voice-agent-asr:gpu` and `hinglish-voice-agent-tts:cpu` / `hinglish-voice-agent-tts:gpu`). This avoids accidentally launching a CUDA-linked ASR image in CPU mode, which otherwise fails because `libcuda.so.1` is unavailable. The GPU ASR image builds whisper.cpp with CUDA for architecture `86` (RTX 3050) using two build jobs. Its executable linker is configured to allow CUDA driver symbols that become available when the container runs with GPU access. The GPU override selects CUDA-enabled ASR and llama.cpp, while deliberately keeping TTS on its CPU image: the CUDA TTS container was killed with exit code `137` during startup on this 6 GB GPU. This hybrid mode avoids TTS startup failure while retaining GPU acceleration for ASR and LLM.

Confirm GPU usage and model startup:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs --tail 60 asr
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs --tail 60 tts
docker compose -f docker-compose.yml -f docker-compose.gpu.yml logs --tail 30 llm
docker exec hinglish-voice-agent-tts-1 python -c "import torch; print('TTS CUDA available:', torch.cuda.is_available())"
docker exec hinglish-voice-agent-asr-1 nvidia-smi -L
```

Look for `using CUDA0 backend` in ASR logs, `loading Hinglish finetune` followed by `tts ready` in TTS logs, and a healthy LLM. GPU mode intentionally uses CPU for TTS, so `torch.cuda.is_available()` in the TTS container should be `False`. TTS health may return connection refused while it downloads and initializes its base model; wait for `tts ready`, then query `/health` again.

Compose environment settings are read when the API container starts. Supported project settings include `ASR_LANGUAGE` (`hi` or `auto`, default `auto`), `LLM_TEMPERATURE` (default `0.2`), `LLM_MODEL_FILE` (default `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`; set `qwen3-0.6b-assistant-Q4_K_M.gguf` to roll back), `LLM_CTX`, and `LLM_MAX_TOKENS`. Put overrides in `.env` and recreate the API after changing them. The download script verifies both GGUFs by SHA-256. The 4B model is the default; its reply quality has not been benchmarked yet.

## Test and compare CPU vs GPU

Use the same sample and command for each mode. Run one mode at a time because both configurations use the same host ports (`8000`, `9001`, `9002`, and `9003`) and the GPU stack shares VRAM between services.

CPU run:

```powershell
.\start.ps1
python client/live.py --file samples/hinglish-sample.wav --no-play
python client/live.py --file samples/sample-2.mp4 --no-play
```

The MP4 command was verified on CPU and returned a transcription and spoken reply. Input audio/video must be readable by FFmpeg.

GPU run (GPU ASR and LLM, CPU TTS):

```powershell
.\start.ps1 -Gpu
python client/live.py --file samples/hinglish-sample.wav --no-play
python client/live.py --file samples/sample-2.mp4 --no-play
python client/live.py --file samples/sample-3.mp4 --no-play
```

The `sample-3.mp4` command was verified with this hybrid GPU mode; the sample completed in about 21.9 seconds. This is a single run, not a CPU/GPU benchmark comparison.

For interactive microphone mode, omit `--file samples/hinglish-sample.wav`. Omit `--no-play` to play the synthesized answer. The client prints stage timings for audio decode, ASR, LLM, TTS, and total time. First-run measurements can include model downloads and initialization; wait for all services to be ready and compare subsequent runs.

### Latest hybrid GPU benchmarks and ASR language comparison

Measured on the RTX 3050 hybrid configuration (GPU ASR/LLM, CPU TTS), with a fresh conversation session per clip. Timings are milliseconds; single runs vary with host load and reply length.

| Sample | ASR setting | ASR | LLM | TTS | Total | Transcript |
|---|---|---:|---:|---:|---:|---|
| `sample-2.mp4` | `hi` | 639 | 75 | 3,979 | 4,792 | India ki raajadhaani kaun si hai? |
| `sample-2.mp4` | `auto` | 822 | 69 | 4,031 | 4,985 | India ki raajadhaani kaun si hai? |
| `sample-3.mp4` | `hi` | 576 | 75 | 6,494 | 7,196 | `on.` |
| `sample-3.mp4` | `auto` | 892 | 136 | 7,714 | 8,806 | Mujhe joke sunao. |
| `sample-4.mp4` | `hi` | 693 | 88 | 7,275 | 8,111 | `on.` |
| `sample-4.mp4` | `auto` | 1,052 | 277 | 20,615 | 22,006 | Chaay kaise banti hai simple step batao. |
| `sample-5.mp4` | `hi` | 591 | 166 | 8,756 | 9,573 | `nameshate, aap kaise ho?` |
| `sample-5.mp4` | `auto` | 825 | 176 | 9,543 | 10,615 | Namaste, aap kaise ho? |
| `sample-6.mp4` | `hi` | 701 | 181 | 10,419 | 11,358 | `on plus do kitna hota hai?` |
| `sample-6.mp4` | `auto` | 768 | 150 | 9,665 | 10,631 | Do plus do kitna hota hai? |
| `sample-7.mp4` | `hi` | 756 | 305 | 19,567 | 20,681 | Mujhe weekends par kya karna chaahie? |
| `sample-7.mp4` | `auto` | 795 | 278 | 15,165 | 16,301 | Mujhe weekends par kya karna chaahie? |
| `sample-3.mp4` | `auto`, warm rerun | 590 | 143 | 11,835 | 12,678 | `on.` |

Across samples 2–7, median ASR time was 0.67 s with `hi` and 0.82 s with `auto`; median end-to-end time was 8.84 s and 10.62 s respectively. No verified reference transcripts are available for these clips, so this is informal transcript inspection, not WER. `auto` recovered full utterances in samples 3 and 4 where `hi` returned only `on.`, and recognized `Namaste` in sample 5. Neither setting is uniformly accurate; `auto` is the current default to reduce clipped transcripts, pending evaluation against human-reviewed references.

The LLM returned irrelevant or fabricated answers, including an invented interest rate for the arithmetic sample. Faster inference does not improve answer quality; do not treat replies as facts or financial advice. CUDA TTS previously exited with code `137`, so GPU mode keeps TTS on CPU.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Checks ASR, LLM, and TTS service availability |
| `POST` | `/turn` | Accepts `session_id` and uploaded audio; returns transcript, reply, WAV audio as base64, and stage timings |
| `POST` | `/reset` | Clears a session's conversation history |

The API listens on `http://127.0.0.1:8000`; the LLM health endpoint is `http://127.0.0.1:9002/health`.

## Included sample media

The `samples/` directory contains the supplied Hinglish audio and MP4 test clips. Test any supported file with the host client; use the project virtual environment on Windows:

```powershell
python client/live.py --file .\samples\hinglish-sample.wav --no-play
python client/live.py --file .\samples\sample-6.mp4 --no-play
```

The client sends the media to the API, where FFmpeg extracts/converts the audio before ASR. The input must be a media format that FFmpeg can read. Omit `--no-play` to play the generated response. For unrelated questions, use a distinct `--session` value or reset the session so prior conversation turns do not carry over:

```powershell
python client/live.py --file .\samples\sample-6.mp4 --session sample-6-check --no-play
```

`hinglish-sample.wav` is an 8.28-second, 16 kHz, mono, 16-bit PCM human recording of Hindi-English mixed speech. It comes from the `dianavdavidson/MUCS-Hinglish` test corpus, segment `103085_w5Jyq3XMbb3WwiKQ_0000` (MUCS 2021 Hindi-English code-switched corpus), and is licensed CC BY 4.0. If you copy or redistribute this sample, credit that source and retain its license attribution. Its transcript is:

```text
लिबर ऑफिस impress में एक प्रस्तुति document बनाना और बुनियादी formatting के इस spoken tutorial में आपका स्वागत है
```

A rough romanized form is `libre office impress mein ek prastuti document banana aur buniyadi formatting ke is spoken tutorial mein aapka swagat hai`. This is a spoken-tutorial sample, not a banking query; it mainly checks transcription, and a generic LLM reply is expected.

## Troubleshooting

- **Compose cannot find its YAML files:** run commands from the repository root, where both Compose files are located.
- **Health reports TTS connection refused:** inspect TTS logs and wait until `tts ready` appears; on first start, model weights are downloaded.
- **GPU is unavailable in containers:** confirm `nvidia-smi` works on Windows and the `docker run --gpus all ... nvidia-smi` probe succeeds.
- **CPU ASR says `libcuda.so.1` is missing:** use `docker compose up --build -d` with only `docker-compose.yml`; its ASR image is tagged `hinglish-voice-agent-asr:cpu`.
- **GPU ASR CUDA build fails:** preserve the architecture `86`, linker flag, and reduced build job count in `services/asr/Dockerfile`; inspect the end of the build output.
- **Need to see current logs:** `docker compose logs --tail 60 asr`, `docker compose logs --tail 60 tts`, and `docker compose logs --tail 30 llm`; add both Compose files to these commands for the GPU configuration.

## Scope and safety

This is a local prototype, not a telephony deployment. Telephony, streaming speech, consent logging, eligibility-service integration, and human escalation are not implemented. The small LLM must not be treated as a source of current financial facts; connect real financial data and validation services before any real customer use.
