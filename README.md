# Hinglish AI Voice Agent

Local Hinglish AI voice-agent prototype for banking, NBFC, and fintech conversations. It handles speech-to-speech interaction through a terminal client; telephony integration is not included yet.

## Architecture

Client records or loads audio → API normalizes it with FFmpeg → ASR transcribes speech → LLM creates a reply → TTS generates speech → API returns transcript, reply, and WAV audio.

## Services

Four Docker Compose services:

- FastAPI orchestration API
- whisper.cpp ASR
- llama.cpp LLM server
- Chatterbox TTS

## Models

- Whisper Apex Hinglish Q8 with Silero VAD
- Qwen3 0.6B assistant Q4_K_M
- Chatterbox Turbo with a Hinglish finetune and reference voice

## Tech stack

- Python 3.11 in service containers; FastAPI and HTTPX
- whisper.cpp/C++; llama.cpp; PyTorch and Chatterbox; FFmpeg; Docker Compose
- Local client: Python 3.12 with uv, NumPy, sounddevice, and requests

## Interfaces

API endpoints:

| Method | Path | Body | Returns |
|--------|------|------|---------|
| GET | `/health` | — | state of asr, llm, tts |
| POST | `/turn` | `session_id`, file `audio` | `{transcript, reply, audio_wav_b64, timings_ms}` |
| POST | `/reset` | `session_id` | clears history |

The client supports microphone mode and file-based WAV testing.

## Current runtime

- CPU configuration works.
- The GPU Compose override exists, but GPU acceleration still needs setup and the previous CUDA ASR image build hit a linker error.

## Measured performance

One sample took about 32 seconds end to end on CPU, mostly ASR and TTS. GPU acceleration is a likely next step for a calling-agent use case; actual gains need benchmarking.

## Current scope

Local prototype. Production telephony, streaming responses, consent logging, eligibility integrations, and human handoff are future work.
