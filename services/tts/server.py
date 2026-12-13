"""Chatterbox Turbo Hinglish TTS over HTTP.

Loads the base ResembleAI/chatterbox-turbo engine, then replaces its T3
weights with the Hindi/Hinglish finetune (t3_turbo_finetuned.safetensors).

POST /tts   {"text": "..."}          -> audio/wav
GET  /health                          -> {"status": "ok", ...}
"""

import io
import logging
import os

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tts")

DEVICE = os.getenv("TTS_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
FINETUNE_PATH = os.getenv(
    "TTS_FINETUNE_PATH", "/models/t3_turbo_finetuned.safetensors"
)
REFERENCE_WAV = os.getenv("TTS_REFERENCE_WAV", "/models/reference.wav")
TEMPERATURE = float(os.getenv("TTS_TEMPERATURE", "0.5"))
SAMPLE_RATE = 24000

app = FastAPI(title="Chatterbox Turbo Hinglish TTS")
engine = None
ready = False


def load_engine() -> None:
    """Build the engine once. Keeps a clear error if weights are missing."""
    global engine, ready

    from chatterbox.tts_turbo import ChatterboxTurboTTS

    log.info("loading base chatterbox-turbo on %s", DEVICE)
    engine = ChatterboxTurboTTS.from_pretrained(device=DEVICE)

    if not os.path.isfile(FINETUNE_PATH):
        log.warning(
            "finetune weights not found at %s -- running the English base model",
            FINETUNE_PATH,
        )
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
    except Exception:  # keep the container up so /health can report the reason
        log.exception("tts failed to load")


class TTSRequest(BaseModel):
    text: str
    temperature: float | None = None


@torch.inference_mode()
def synthesize(text: str, temperature: float) -> bytes:
    kwargs = {"text": text, "temperature": temperature}
    if os.path.isfile(REFERENCE_WAV):
        kwargs["audio_prompt_path"] = REFERENCE_WAV
    wav = engine.generate(**kwargs)
    pcm = wav.squeeze().detach().cpu().numpy().astype(np.float32)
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
    audio = synthesize(text, req.temperature or TEMPERATURE)
    return Response(content=audio, media_type="audio/wav")
