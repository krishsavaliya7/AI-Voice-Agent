"""Chatterbox Turbo Hinglish TTS over HTTP."""

import io
import logging
import os

import numpy as np
import soundfile as sf
try:
    import torch
except ImportError:
    torch = None

from audio import collapse_silence
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tts")

DEVICE = os.getenv("TTS_DEVICE", "cuda" if torch is not None and torch.cuda.is_available() else "cpu")
FINETUNE_PATH = os.getenv("TTS_FINETUNE_PATH", "/models/t3_turbo_finetuned.safetensors")
REFERENCE_WAV = os.getenv("TTS_REFERENCE_WAV", "/models/reference.wav")
TEMPERATURE = float(os.getenv("TTS_TEMPERATURE", "0.5"))
REPETITION_PENALTY = float(os.getenv("TTS_REPETITION_PENALTY", "1.2"))
TOP_P = float(os.getenv("TTS_TOP_P", "0.95"))
TOP_K = int(os.getenv("TTS_TOP_K", "1000"))
MAX_PAUSE_MS = int(os.getenv("TTS_MAX_PAUSE_MS", "0"))
SAMPLE_RATE = 24000

app = FastAPI(title="Chatterbox Turbo Hinglish TTS")
engine = None
ready = False


def load_engine() -> None:
    global engine, ready
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    log.info("loading base chatterbox-turbo on %s", DEVICE)
    engine = ChatterboxTurboTTS.from_pretrained(device=DEVICE)
    if not os.path.isfile(FINETUNE_PATH):
        log.warning("finetune weights not found at %s -- running the English base model", FINETUNE_PATH)
    else:
        from chatterbox.models.t3.t3 import T3
        from safetensors.torch import load_file

        log.info("loading Hinglish finetune from %s", FINETUNE_PATH)
        hp = engine.t3.hp
        hp.text_tokens_dict_size = 50276
        new_t3 = T3(hp=hp)
        if hasattr(new_t3.tfmr, "wte"):
            del new_t3.tfmr.wte
        state = load_file(FINETUNE_PATH, device="cpu")
        new_t3.load_state_dict(state, strict=True)
        engine.t3 = new_t3.to(DEVICE).eval()
    if not os.path.isfile(REFERENCE_WAV):
        log.warning("reference voice not found at %s -- default voice", REFERENCE_WAV)
    ready = True
    log.info("tts ready")


@app.on_event("startup")
def startup() -> None:
    try:
        load_engine()
    except Exception:
        log.exception("tts failed to load")


class TTSRequest(BaseModel):
    text: str
    temperature: float | None = None
    repetition_penalty: float | None = None
    top_p: float | None = None
    top_k: int | None = None


def _inference_mode():
    return torch.inference_mode() if torch is not None else (lambda function: function)


@_inference_mode()
def synthesize(text: str, temperature: float, repetition_penalty: float,
               top_p: float, top_k: int) -> bytes:
    kwargs = {"text": text, "temperature": temperature,
              "repetition_penalty": repetition_penalty, "top_p": top_p, "top_k": top_k}
    if os.path.isfile(REFERENCE_WAV):
        kwargs["audio_prompt_path"] = REFERENCE_WAV
    wav = engine.generate(**kwargs)
    pcm = wav.squeeze().detach().cpu().numpy().astype(np.float32)
    pcm = collapse_silence(pcm, SAMPLE_RATE)
    buf = io.BytesIO()
    sf.write(buf, pcm, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if ready else "loading", "device": DEVICE,
            "finetune": os.path.isfile(FINETUNE_PATH)}


@app.post("/tts")
def tts(req: TTSRequest) -> Response:
    if not ready:
        raise HTTPException(status_code=503, detail="tts model not loaded yet")
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="empty text")
    temperature = req.temperature if req.temperature is not None else TEMPERATURE
    repetition_penalty = req.repetition_penalty if req.repetition_penalty is not None else REPETITION_PENALTY
    top_p = req.top_p if req.top_p is not None else TOP_P
    top_k = req.top_k if req.top_k is not None else TOP_K
    log.info("tts request temperature=%s repetition_penalty=%s top_p=%s top_k=%s max_pause_ms=%s",
             temperature, repetition_penalty, top_p, top_k, MAX_PAUSE_MS)
    audio = synthesize(text, temperature, repetition_penalty, top_p, top_k)
    return Response(content=audio, media_type="audio/wav")
