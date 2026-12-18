import argparse
import csv
import http.client
import json
import math
import mimetypes
import re
import statistics
import string
import subprocess
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

from jiwer import cer, wer

EVAL_DIR = Path(__file__).resolve().parent


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(" " if char in string.punctuation or char in "।॥" else char
                   for char in text)
    return re.sub(r"\s+", " ", text).strip()


def median(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot calculate median of no values")
    return statistics.median(values)


def percentile95(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot calculate percentile of no values")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def score_reference(reference: str, transcript: str, verified: str) -> tuple[str | float, str | float]:
    flag = verified.strip().lower()
    if flag not in {"yes", "no"}:
        raise ValueError(f"verified must be yes or no, got {verified!r}")
    if flag == "no":
        return "n/a (unverified reference)", "n/a (unverified reference)"
    return wer(normalize(reference), normalize(transcript)), cer(normalize(reference), normalize(transcript))


def accuracy_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if row["verified"].strip().lower() == "yes"]


def load_refs(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    required = {"file", "reference", "verified"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain file,reference,verified columns and at least one row")
    for row in rows:
        if row["verified"].strip().lower() not in {"yes", "no"}:
            raise ValueError(f"invalid verified value for {row['file']!r}: {row['verified']!r}")
        audio = (EVAL_DIR / row["file"]).resolve()
        if not audio.is_file():
            raise FileNotFoundError(f"audio file for {row['file']!r} does not exist: {audio}")
    return rows


def turn(api_url: str, audio_path: Path, session_id: str) -> tuple[dict, float]:
    parsed = urlparse(api_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"invalid API URL: {api_url}")
    boundary = "----T3Eval" + uuid.uuid4().hex
    audio = audio_path.read_bytes()
    mime = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"
    body = bytearray()
    body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"session_id\"\r\n\r\n{session_id}\r\n".encode())
    body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"{audio_path.name}\"\r\nContent-Type: {mime}\r\n\r\n".encode())
    body.extend(audio)
    body.extend(f"\r\n--{boundary}--\r\n".encode())
    connection_class = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    connection = connection_class(parsed.hostname, parsed.port, timeout=300)
    path = (parsed.path.rstrip("/") if parsed.path else "") + "/turn"
    started = time.perf_counter()
    try:
        connection.request("POST", path, bytes(body), {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        response = connection.getresponse()
        payload = response.read()
        elapsed = time.perf_counter() - started
        if response.status != 200:
            raise RuntimeError(f"/turn failed for {audio_path.name}: HTTP {response.status}: {payload[:500].decode(errors='replace')}")
        return json.loads(payload.decode("utf-8")), elapsed
    finally:
        connection.close()


def inspect_runtime() -> dict[str, str]:
    result = subprocess.run(
        ["docker", "inspect", "hinglish-voice-agent-api-1", "hinglish-voice-agent-llm-1",
         "hinglish-voice-agent-asr-1", "hinglish-voice-agent-tts-1",
         "--format", "{{.Name}}|{{.Config.Image}}|{{json .Config.Env}}"],
        capture_output=True, text=True, check=True,
    )
    services = {}
    for line in result.stdout.splitlines():
        name, image, env_json = line.split("|", 2)
        service_name = name.strip("/").removesuffix("-1").rsplit("-", 1)[-1]
        services[service_name] = (image, json.loads(env_json))
    api_image, api_env = services["api"]
    _, tts_env = services["tts"]
    return {
        "profile": "GPU hybrid" if services["asr"][0].endswith(":gpu") else "CPU",
        "asr_language": next((x.split("=", 1)[1] for x in api_env if x.startswith("ASR_LANGUAGE=")), "unknown"),
        "llm_model_file": next((x.split("=", 1)[1] for x in api_env if x.startswith("LLM_MODEL=")), "unknown"),
        "tts_device": next((x.split("=", 1)[1] for x in tts_env if x.startswith("TTS_DEVICE=")), "unknown"),
        "api_image": api_image,
        "clip_origin": "project samples/ directory; recording ownership unverified",
    }


def run(api_url: str, refs_path: Path, output_path: Path) -> list[dict]:
    refs = load_refs(refs_path)
    conditions = inspect_runtime()
    conditions["clip_count"] = str(len(refs))
    results = []
    print("Normalization: lowercase, remove punctuation, collapse whitespace; digits retained.")
    print("WER is relative for Roman Hinglish spelling variation; CER is a cross-check.")
    print("Run conditions: " + json.dumps(conditions, ensure_ascii=False))
    for index, row in enumerate(refs, start=1):
        audio_path = (EVAL_DIR / row["file"]).resolve()
        response, ttfa = turn(api_url, audio_path, f"t3-eval-{uuid.uuid4().hex[:12]}")
        transcript = response.get("transcript", "")
        timings = response.get("timings_ms") or {}
        row_wer, row_cer = score_reference(row["reference"], transcript, row["verified"])
        result = {
            "file": row["file"], "reference": row["reference"], "verified": row["verified"],
            "transcript": transcript, "wer": row_wer, "cer": row_cer,
            "decode_ms": timings.get("decode", ""), "asr_ms": timings.get("asr", ""),
            "llm_ms": timings.get("llm", ""), "tts_ms": timings.get("tts", ""),
            "total_ms": timings.get("total", ""), "ttfa_s": ttfa,
            **conditions,
        }
        results.append(result)
        print(json.dumps({"item": index, "file": row["file"], "verified": row["verified"],
                          "transcript": transcript, "wer": row_wer, "cer": row_cer,
                          "ttfa_s": ttfa, "timings_ms": timings}, ensure_ascii=False))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    verified = accuracy_rows(results)
    if verified:
        for metric in ("wer", "cer"):
            values = [float(row[metric]) for row in verified]
            print(f"{metric}: median={median(values):.6f}, p95={percentile95(values):.6f} ({len(verified)} verified clips)")
    else:
        print("WER/CER summary: skipped; no verified references.")
    for metric in ("ttfa_s", "total_ms"):
        values = [float(row[metric]) for row in results]
        print(f"{metric}: median={median(values):.6f}, p95={percentile95(values):.6f}")
    print(f"Wrote {len(results)} rows to {output_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--refs", type=Path, default=EVAL_DIR / "refs.csv")
    parser.add_argument("--output", type=Path, default=EVAL_DIR / "results.csv")
    args = parser.parse_args()
    run(args.api, args.refs, args.output)


if __name__ == "__main__":
    main()
