# Multilingual AI Voice Agent for Financial Services — Technical Build Plan

Project: Hinglish AI Voice Agent (Banks / NBFCs / Fintechs)
Phase: Phase 1 — Web/CLI MVP (no telephony yet)
Status: Planned — not yet executed
Hardware: Laptop, RTX 3050 6GB VRAM, i5-13th Gen HX, 16 GB RAM
Target: Platform-independent, Dockerized, open-source only

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Client (Browser / CLI)                   │
│              Mic audio → Hinglish reply audio               │
└──────────────────────────┬──────────────────────────────────┘
                           │ WebSocket / HTTP
┌──────────────────────────▼──────────────────────────────────┐
│                    Python FastAPI (Glue)                    │
│          Orchestrates: ASR → LLM → TTS pipeline             │
└──────────┬──────────────┬──────────────┬────────────────────┘
           │              │              │
┌──────────▼────────┐ ┌───▼────────┐ ┌─▼──────────────┐
│   whisper.cpp     │ │   Ollama   │ │ Chatterbox     │
│   (ASR + VAD)     │ │   (LLM)    │ │   Turbo (TTS)  │
│  Apex Hinglish    │ │ qwen3-0.6b │ │  Hinglish      │
│   q8_0 GGML       │ │ assistant  │ │  TTS           │
│                   │ │   GGUF     │ │                │
└───────────────────┘ └────────────┘ └────────────────┘
           │              │              │
           └──────────────┴──────────────┘
                    │
          [fast-dpdfnet ONNX]  (optional denoise layer)
                    │
            All models pinned by SHA-256
```

## 2. Verified Component Stack (Updated)

| Layer | Component | Model | Size | License |
|---|---|---|---|---|
| ASR | whisper.cpp (C++ binary) | Marquestra/Whisper-Hindi2Hinglish-Apex-GGML q8_0 | 834 MB | Apache-2.0 |
| VAD | whisper.cpp built-in | Silero VAD GGML | ~864 KB | MIT |
| LLM | Ollama / llama.cpp | kiishan/qwen3-0.6b-assistant-gguf | ~0.5–0.7 GB | Verify on HF |
| TTS | Chatterbox Turbo | ketav/chatterbox-turbo-hinglish | ~0.5–1 GB | Verify license |
| Denoise | fast-dpdfnet (ONNX) | Ceva DPDFNet baseline | 2.8–8.2 MB | Apache-2.0 |
| Glue | Python FastAPI | custom | — | — |

### LLM Change Notes

- Previous: mradermacher/Qwen3-0.6B-English-Hinglish-GGUF (explicitly Hinglish-fine-tuned)
- New: kiishan/qwen3-0.6b-assistant-gguf (general assistant GGUF)
- Action needed: Verify this model handles Hinglish input/output. If it struggles with code-mixed Hindi-English, you may need to add a Hinglish→English translation step before the LLM, or switch back to a Hinglish-specific fine-tune.

## 3. Directory Structure (suggested)

```
voice-agent/
├── docker-compose.yml
├── .env.example
├── models/
│   ├── asr/
│   │   ├── ggml-apex-hinglish-q8_0.bin        (SHA-256 pinned)
│   │   └── ggml-silero-v5.1.2.bin             (VAD model)
│   ├── llm/
│   │   └── qwen3-0.6b-assistant.Q4_K_M.gguf
│   └── tts/
│       └── chatterbox-hinglish weights
├── services/
│   ├── asr/
│   │   ├── Dockerfile
│   │   └── entrypoint.sh
│   ├── llm/
│   │   └── Dockerfile
│   ├── tts/
│   │   └── Dockerfile
│   └── api/
│       ├── Dockerfile
│       ├── requirements.txt
│       └── main.py
├── scripts/
│   └── download-models.sh
└── README.md
```

## 4. Model Verification Checklist (do this before building)

### ASR — Marquestra/Whisper-Hindi2Hinglish-Apex-GGML

- Download ggml-apex-hinglish-q8_0.bin (834 MB)
- Verify SHA-256 checksum against HF page
- Test with `whisper-cli -m model.bin -l en --vad --vad-model silero.bin -f sample.wav`
- Confirm output is romanized Hinglish, not Devanagari

### LLM — kiishan/qwen3-0.6b-assistant-gguf

- Download GGUF quant (Q4_K_M recommended, ~0.5–0.7 GB)
- Verify license on Hugging Face page (commercial use for financial product?)
- Verify Hinglish capability: send "mujhe loan ki jaankari chahiye" and confirm it replies in Hinglish, not just English
- If Hinglish is weak, consider adding a translation wrapper or switching to a Hinglish fine-tune

### TTS — ketav/chatterbox-turbo-hinglish (PENDING LICENSE CHECK)

- CRITICAL: Confirm license permits commercial use in a financial product
- If not acceptable, fallback: Saravananravi/indicf5-hinglish (Apache-2.0)
- Prepare 5–10s reference audio for voice cloning

### Denoise — fast-dpdfnet

- Download Ceva DPDFNet baseline ONNX
- Verify Apache-2.0 license
- Test CLI: `fast-dpdfnet enhance noisy.wav clean.wav`

## 5. Implementation Order (Phase 1 — CLI/Web MVP)

### Step 1: Build whisper.cpp

- Clone ggml-org/whisper.cpp
- Build with CUDA support for RTX 3050 (WHISPER_CUDA=1)
- Also build CPU-only variant for server deployment
- Download Apex q8_0 GGML + Silero VAD model with SHA-256 verification

### Step 2: Set up Ollama / llama.cpp

- Pull kiishan/qwen3-0.6b-assistant-gguf GGUF
- Verify Hinglish conversation works locally (critical check)

### Step 3: Set up Chatterbox Turbo TTS

- Install with PyTorch + CUDA on RTX 3050
- Test Hinglish text → WAV output
- If license blocks commercial use, switch to IndicF5 fallback

### Step 4: Python FastAPI glue service

- WebSocket endpoint for audio in/out
- Pipeline: mic audio → fast-dpdfnet denoise → whisper.cpp stream → LLM → TTS → audio back
- VAD gating between segments

### Step 5: End-to-end CLI test

- Record WAV, run through full pipeline, verify Hinglish in → Hinglish out
- Measure end-to-end latency (target: <1s per turn)

## 6. Docker Compose Plan (Phase 1 only — no telephony)

Services (4 containers):

1. `asr` — whisper.cpp binary + models (CUDA or CPU)
2. `llm` — Ollama or llama.cpp-server with kiishan/qwen3-0.6b-assistant-gguf
3. `tts` — Chatterbox Turbo + models
4. `api` — Python FastAPI glue

Key constraints:

- Model files pinned by SHA-256 in download-models.sh
- Volumes for model persistence (avoid re-download on restart)
- NVIDIA Container Toolkit for GPU passthrough on RTX 3050
- CPU-only fallback profile for servers without GPU
- No telephony services — added in Phase 2 only

Not included in Phase 1 Docker:

- Telephony provider (Edesy / RingTrunk / CallMissed)
- WhatsApp/SMS gateway
- CRM integration
- OTP/consent modules
- Human escalation

## 7. Phase 2 Upgrade Path (later, not now)

| Addition | Component | Notes |
|---|---|---|
| Telephony | Edesy Voice API or RingTrunk SIP | Needs Indian KYC for +91 number; Rs 0.50/min |
| Echo cancel | voiceclean (SpeexDSP AEC) | Prevents bot TTS bleeding into caller mic |
| Denoise | fast-dpdfnet ONNX | Already in stack, just enable |
| OTP capture | Voice DTMF / speech digits | Collect via voice |
| Consent logging | Structured log + CRM API | Financial compliance |
| Eligibility estimate | LLM + backend API | Loan amount, EMI, documents |
| WhatsApp/SMS follow-up | Twilio / MSG91 / local provider | Document upload links |
| Human escalation | Transfer to live agent | Complex cases |
| CRM-ready summary | JSON payload | Structured conversation data |
| Secure REST API | FastAPI + auth | Banking/fintech integration |

## 8. Open Decisions Needed Before Build

> RESOLVED (Dec 2026). All licenses are clear for commercial use:
> ASR Apache-2.0, Silero VAD MIT, LLM Apache-2.0, Chatterbox Turbo base MIT,
> Hinglish TTS finetune MIT. Keep the IndicF5 fallback unused.
> Interface: live terminal mode (`client/live.py`), no browser page.
> The LLM card warns against financial facts, so the system prompt blocks
> made-up rates, fees, EMIs and eligibility results.

1. **TTS license**: Confirm ketav/chatterbox-turbo-hinglish permits commercial use. If not, fallback to Saravananravi/indicf5-hinglish (Apache-2.0).
2. **LLM Hinglish verification**: Test kiishan/qwen3-0.6b-assistant-gguf with Hinglish input. If it replies only in English, decide: add translation wrapper, or switch to a Hinglish fine-tune.
3. **Execution trigger**: I am in read-only Plan Mode and cannot create files. Copy the above into a file yourself, then tell me when you want me to generate the actual docker-compose.yml, Dockerfiles, download-models.sh, and Python code.
4. **Phase 1 interface**: CLI-only (WAV file in/out) or add a minimal HTML/JS WebSocket frontend for browser mic testing?

## 9. Success Criteria (Phase 1)

- whisper.cpp transcribes Hinglish mic audio to romanized text with VAD
- kiishan/qwen3-0.6b-assistant-gguf generates coherent reply to financial queries (in Hinglish or English)
- Chatterbox Turbo (or fallback) speaks reply as audio
- Full pipeline runs end-to-end in <1s per turn on RTX 3050
- `docker compose up` brings all 4 services up on any Linux host with Docker
- All model files have verified SHA-256 checksums
