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
import agent
import tts_text
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")

ASR_URL = os.getenv("ASR_URL", "http://asr:8080").rstrip("/")
LLM_URL = os.getenv("LLM_URL", "http://llm:8080").rstrip("/")
TTS_URL = os.getenv("TTS_URL", "http://tts:8080").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-0.6b-assistant-Q4_K_M.gguf")
DENOISE_CMD = os.getenv("DENOISE_CMD", "").strip()  # e.g. "fast-dpdfnet enhance {in} {out}"
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "8"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "80"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
ASR_LANGUAGE = os.getenv("ASR_LANGUAGE", "hi")

SESSION_LIMIT = 200
sessions: dict[str, list[dict]] = {}
loan_types: dict[str, str] = {}
agent.load_config()  # fail loud at startup if config/agent.toml is broken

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
    cfg = agent.load_config()
    history = sessions.setdefault(session_id, [])
    found = agent.detect_loan_type(text, cfg)
    if found:
        loan_types[session_id] = found

    if not history:
        reply = cfg["company"]["greeting"].strip()  # first turn: greet, ask name, no LLM call
    else:
        reply = agent.below_minimum_reply(text, cfg)
        if reply is None:
            reply = agent.documents_reply(text, history, cfg)
        if reply is None:
            messages = [{"role": "system",
                     "content": agent.build_prompt(cfg, loan_types.get(session_id))}]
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
            reply = agent.limit_sentences(reply, 2)

    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})
    if len(history) > MAX_HISTORY_TURNS * 2:
        del history[:-(MAX_HISTORY_TURNS * 2)]
    if len(sessions) > SESSION_LIMIT:
        old_id = next(iter(sessions))
        sessions.pop(old_id)
        loan_types.pop(old_id, None)
    return reply


def speak(text: str) -> bytes:
    prepared = ". ".join(tts_text.prepare_tts_text(text))
    r = client.post(f"{TTS_URL}/tts", json={"text": prepared})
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
    loan_types.pop(session_id, None)
    return {"status": "reset", "session_id": session_id}


class ChatRequest(BaseModel):
    session_id: str = "default"
    text: str


@app.post("/chat")
def chat(request: ChatRequest) -> dict:
    reply = ask_llm(request.session_id, request.text)
    mobile = agent.find_mobile(request.text)
    if mobile:
        agent.save_lead(request.session_id, mobile, loan_types.get(request.session_id),
                        sessions.get(request.session_id, []))
    return {"reply": reply, "loan_type": loan_types.get(request.session_id)}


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
        mobile = agent.find_mobile(transcript)
        if mobile:
            agent.save_lead(session_id, mobile, loan_types.get(session_id),
                            sessions.get(session_id, []))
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
