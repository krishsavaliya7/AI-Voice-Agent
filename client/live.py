#!/usr/bin/env python3
"""Live terminal mode.

Speak Hinglish into the mic. You see the romanized transcript, the agent's
answer as text, and you hear the answer. Press Ctrl+C to stop.

    python client/live.py
    python client/live.py --file sample.wav      # one file, no mic
    python client/live.py --no-play              # text only

Needs: pip install -r client/requirements.txt
"""

import argparse
import base64
import io
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path


def restart_in_project_venv(missing_module: str) -> None:
    """Install client requirements into .venv and relaunch with its Python."""
    root = Path(__file__).resolve().parents[1]
    venv_python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    uv = shutil.which("uv")
    if not uv:
        sys.exit(
            f"Missing module '{missing_module}' in {sys.executable}. "
            "Install uv, then run this command again."
        )

    if not venv_python.exists():
        result = subprocess.run(
            [uv, "venv", str(root / ".venv"), "--python", "3.12"], cwd=root
        )
        if result.returncode:
            sys.exit(result.returncode)

    if os.path.normcase(str(Path(sys.executable).resolve())) == os.path.normcase(str(venv_python.resolve())):
        sys.exit(
            f"Client dependency '{missing_module}' is missing from .venv. "
            "Install it with: uv pip install --python .venv/Scripts/python.exe -r client/requirements.txt"
        )

    result = subprocess.run(
        [uv, "pip", "install", "--python", str(venv_python), "-r", str(root / "client" / "requirements.txt")],
        cwd=root,
    )
    if result.returncode:
        sys.exit(result.returncode)

    result = subprocess.run(
        [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=root
    )
    raise SystemExit(result.returncode)


try:
    import numpy as np
    import requests
    import sounddevice as sd
except ModuleNotFoundError as e:
    restart_in_project_venv(e.name or "unknown module")

SAMPLE_RATE = 16000
BLOCK = int(SAMPLE_RATE * 0.03)  # 30 ms


def rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(block.astype(np.float32))) + 1e-9))


def wav_bytes(pcm: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def calibrate(seconds: float) -> float:
    print("Calibrating room noise, stay quiet for 1s ...", end="", flush=True)
    blocks = []
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=BLOCK) as stream:
        for _ in range(int(seconds / 0.03)):
            data, _ = stream.read(BLOCK)
            blocks.append(rms(data[:, 0]))
    floor = max(float(np.median(blocks)) if blocks else 0.005, 1e-4)
    print(f" floor {floor:.4f}")
    return floor


def record_utterance(floor: float, thresh_mult: float, silence_ms: int,
                     max_seconds: float) -> np.ndarray | None:
    """Wait for speech, then stop after silence_ms of quiet."""
    threshold = floor * thresh_mult
    print("Listening ... (speak now)", flush=True)
    chunks: list[np.ndarray] = []
    quiet_blocks = 0
    quiet_need = max(1, silence_ms // 30)
    started = False
    t_start = time.perf_counter()

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=BLOCK) as stream:
        while True:
            data, _ = stream.read(BLOCK)
            mono = data[:, 0].copy()
            level = rms(mono)

            if not started:
                if level > threshold:
                    started = True
                    chunks.append(mono)
                elif time.perf_counter() - t_start > 30:
                    print("No speech in 30s. Stop.")
                    return None
                continue

            chunks.append(mono)
            quiet_blocks = quiet_blocks + 1 if level <= threshold else 0
            duration = len(chunks) * BLOCK / SAMPLE_RATE
            if quiet_blocks >= quiet_need:
                break
            if duration >= max_seconds:
                break

    audio = np.concatenate(chunks)
    if len(audio) < SAMPLE_RATE * 0.3:
        print("Too short, ignored.")
        return None
    return audio


def play(wav_data: bytes) -> None:
    with wave.open(io.BytesIO(wav_data), "rb") as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    sd.play(pcm.astype(np.float32) / 32768.0, rate)
    sd.wait()


def call_turn(base_url: str, session_id: str, wav_data: bytes) -> dict:
    r = requests.post(
        f"{base_url}/turn",
        data={"session_id": session_id},
        files={"audio": ("turn.wav", wav_data, "audio/wav")},
        timeout=180,
    )
    if r.status_code != 200:
        raise RuntimeError(f"API {r.status_code}: {r.text[:400]}")
    return r.json()


def show(result: dict) -> bytes | None:
    transcript = result.get("transcript") or ""
    reply = result.get("reply") or ""
    if not transcript:
        print("(no speech detected)\n")
        return None
    print(f"You   : {transcript}")
    print(f"Agent : {reply}")
    t = result.get("timings_ms", {})
    print("        " + " | ".join(f"{k} {v}ms" for k, v in t.items()))
    print()
    b64 = result.get("audio_wav_b64")
    return base64.b64decode(b64) if b64 else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Hinglish voice agent, live terminal mode")
    ap.add_argument("--api", default=os.getenv("API_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--session", default="terminal")
    ap.add_argument("--file", help="run one WAV file instead of the mic")
    ap.add_argument("--no-play", action="store_true", help="do not play the answer")
    ap.add_argument("--thresh", type=float, default=3.0,
                    help="speech threshold = noise floor x this (default 3.0)")
    ap.add_argument("--silence-ms", type=int, default=800,
                    help="stop after this much quiet (default 800)")
    ap.add_argument("--max-seconds", type=float, default=15.0)
    args = ap.parse_args()

    base = args.api.rstrip("/")

    try:
        h = requests.get(f"{base}/health", timeout=10).json()
        print(f"API health: {h.get('status')}  {h.get('services')}")
    except Exception as exc:
        print(f"Cannot reach the API at {base}: {exc}")
        print("Start the stack first: docker compose up -d")
        return 1

    if args.file:
        with open(args.file, "rb") as fh:
            result = call_turn(base, args.session, fh.read())
        wav = show(result)
        if wav and not args.no_play:
            play(wav)
        return 0

    requests.post(f"{base}/reset", data={"session_id": args.session}, timeout=10)
    floor = calibrate(1.0)
    print("Ready. Ctrl+C to quit.\n")

    while True:
        try:
            speech = record_utterance(floor, args.thresh, args.silence_ms,
                                      args.max_seconds)
            if speech is None:
                continue
            t0 = time.perf_counter()
            result = call_turn(base, args.session, wav_bytes(speech))
            wav = show(result)
            print(f"        round trip {round((time.perf_counter() - t0) * 1000)}ms\n")
            if wav and not args.no_play:
                play(wav)
        except KeyboardInterrupt:
            print("\nBye.")
            return 0
        except Exception as exc:
            print(f"Error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
