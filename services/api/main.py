"""FastAPI glue: audio in -> ASR -> LLM -> TTS -> audio out.

Endpoints
    GET  /health   health of every model service
    POST /turn     multipart audio (wav/webm/mp3) + form field session_id
                   returns JSON {transcript, reply, audio_wav_b64, timings_ms}
    POST /reset    form field session_id -> clears chat history
"""

import base64
import logging
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")

ASR_URL = os.getenv("ASR_URL", "http://asr:8080").rstrip("/")
LLM_URL = os.getenv("LLM_URL", "http://llm:8080").rstrip("/")
TTS_URL = os.getenv("TTS_URL", "http://tts:8080").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
DENOISE_CMD = os.getenv("DENOISE_CMD", "").strip()  # e.g. "fast-dpdfnet enhance {in} {out}"
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "8"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "160"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
ASR_LANGUAGE = os.getenv("ASR_LANGUAGE", "hi")

DEFAULT_SYSTEM_PROMPT = (
    "You are a polite voice assistant for an Indian bank or NBFC. "
    "The caller speaks Hinglish (Hindi and English mixed). "
    "Answer in the same language the caller used: romanized Hinglish or English, "
    "never Devanagari. Keep every answer to two short sentences, because it is read aloud. "
    "You do not know live interest rates, fees, EMI amounts, account balances or "
    "eligibility results. Never make them up. If asked for them, say you will check "
    "and ask the caller to confirm the loan amount, tenure or documents needed. "
    "Do not give legal or tax advice. "
    "You only help with loans, EMIs, accounts and banking. For anything else, such as "
    "maths, general knowledge or chit-chat, politely say you only help with loan and "
    "banking questions. If the request is unclear, ask the caller to repeat it. /no_think"
)
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)

SESSION_LIMIT = 200
sessions: dict[str, list[dict]] = {}

app = FastAPI(title="Hinglish Voice Agent Glue")

client = httpx.Client(
    timeout=httpx.Timeout(120.0, connect=10.0),
    limits=httpx.Limits(max_connections=8),
)


def to_wav16k(src: Path, dst: Path) -> None:
    """Normalise any input audio to 16 kHz mono WAV with ffmpeg."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-i", str(src), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise HTTPException(400, f"could not read audio: {proc.stderr.strip()[:300]}")


def denoise(src: Path, dst: Path) -> Path:
    """Run the optional denoise command. Returns the file to use next."""
    if not DENOISE_CMD:
        return src
    cmd = shlex.split(DENOISE_CMD.format(**{"in": str(src), "out": str(dst)}))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        log.warning("denoise failed, using raw audio: %s", proc.stderr.strip()[:300])
        return src
    return dst


def transcribe(wav: Path) -> str:
    with wav.open("rb") as fh:
        files = {"file": (wav.name, fh, "audio/wav")}
        data = {"response_format": "json", "temperature": "0.0",
                "language": ASR_LANGUAGE}
        r = client.post(f"{ASR_URL}/inference", files=files, data=data)
    r.raise_for_status()
    body = r.json()
    return (body.get("text") or "").strip()


def ask_llm(session_id: str, text: str) -> str:
    history = sessions.setdefault(session_id, [])
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history[-MAX_HISTORY_TURNS * 2:])
    messages.append({"role": "user", "content": text})

    r = client.post(
        f"{LLM_URL}/v1/chat/completions",
        json={"model": LLM_MODEL, "messages": messages, "stream": False,
              "temperature": LLM_TEMPERATURE, "max_tokens": LLM_MAX_TOKENS,
              "chat_template_kwargs": {"enable_thinking": False}},
    )
    r.raise_for_status()
    reply = r.json()["choices"][0]["message"].get("content")
    reply = (reply or "").strip()
    if not reply:
        reply = "Maaf kijiye, main jawab taiyar nahi kar paaya. Kripya dobara poochhein."

    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})
    if len(history) > MAX_HISTORY_TURNS * 2:
        del history[:-(MAX_HISTORY_TURNS * 2)]
    if len(sessions) > SESSION_LIMIT:
        sessions.pop(next(iter(sessions)))
    return reply


def speak(text: str) -> bytes:
    r = client.post(f"{TTS_URL}/tts", json={"text": text})
    r.raise_for_status()
    return r.content


@app.get("/health")
def health() -> dict:
    out = {"status": "ok", "services": {}}
    probes = {
        "asr": f"{ASR_URL}/",
        "llm": f"{LLM_URL}/health",
        "tts": f"{TTS_URL}/health",
    }
    for name, url in probes.items():
        try:
            r = client.get(url, timeout=5.0)
            out["services"][name] = {"ok": r.status_code < 500, "code": r.status_code}
        except httpx.HTTPError as exc:
            out["services"][name] = {"ok": False, "error": str(exc)}
            out["status"] = "degraded"
    return out


@app.post("/reset")
def reset(session_id: str = Form("default")) -> dict:
    sessions.pop(session_id, None)
    return {"status": "reset", "session_id": session_id}


@app.post("/turn")
def turn(session_id: str = Form("default"),
               audio: UploadFile = File(...)) -> dict:
    t0 = time.perf_counter()
    raw_bytes = audio.file.read()
    if not raw_bytes:
        raise HTTPException(400, "empty audio upload")

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        raw = tmpdir / "input"
        raw.write_bytes(raw_bytes)
        wav = tmpdir / "input.wav"
        to_wav16k(raw, wav)
        t1 = time.perf_counter()

        denoised = denoise(wav, tmpdir / "clean.wav")
        t2 = time.perf_counter()

        try:
            transcript = transcribe(denoised)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"asr failed: {exc}") from exc
        t3 = time.perf_counter()

        if not transcript:
            return {"transcript": "", "reply": "", "audio_wav_b64": None,
                    "timings_ms": {"decode": round((t1 - t0) * 1000),
                                   "asr": round((t3 - t2) * 1000)},
                    "note": "no speech detected"}

        try:
            reply = ask_llm(session_id, transcript)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"llm failed: {exc}") from exc
        t4 = time.perf_counter()

        try:
            wav_out = speak(reply)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"tts failed: {exc}") from exc
        t5 = time.perf_counter()

    return {
        "transcript": transcript,
        "reply": reply,
        "audio_wav_b64": base64.b64encode(wav_out).decode("ascii"),
        "timings_ms": {
            "decode": round((t1 - t0) * 1000),
            "denoise": round((t2 - t1) * 1000),
            "asr": round((t3 - t2) * 1000),
            "llm": round((t4 - t3) * 1000),
            "tts": round((t5 - t4) * 1000),
            "total": round((t5 - t0) * 1000),
        },
    }
