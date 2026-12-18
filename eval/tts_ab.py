import argparse
import csv
import json
import re
import random
import urllib.error
import urllib.request
import wave
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
SCRIPTS = {
    "roman": [
        "Namaste, Gruhfin mein aapka swagat hai.",
        "Aap apna naam bataiye.",
        "Aapko kis tarah ka loan chahiye?",
        "Kya aap home loan ke liye pooch rahe hain?",
        "Aapko kitna loan amount chahiye?",
        "Pachis lakh minimum loan amount hai.",
        "Company aapse contact karegi.",
        "Kripya apna mobile number bataiye.",
        "Aap salaried hain ya self employed?",
        "Last three months ki pay slip chahiye.",
        "GST return aur business ke documents chahiye.",
        "Interest rate eight percent se shuru hota hai.",
        "Exact rate eligibility par depend karega.",
        "EMI kitni banegi, yeh loan amount par depend karta hai.",
        "Aadhaar number phone par share na karein.",
        "Officer aapko secure link bhejega.",
        "Aapka home loan transfer ho sakta hai.",
        "Property ke papers ready rakhiye.",
        "Hamare officer aapko call karenge.",
        "Gruhfin se baat karne ke liye dhanyavaad.",
    ],
    "devanagari": [
        "नमस्ते, Gruhfin में आपका स्वागत है।",
        "आप अपना नाम बताइए।",
        "आपको किस तरह का लोन चाहिए?",
        "क्या आप होम लोन के लिए पूछ रहे हैं?",
        "आपको कितना लोन अमाउंट चाहिए?",
        "पच्चीस लाख मिनिमम लोन अमाउंट है।",
        "कंपनी आपसे संपर्क करेगी।",
        "कृपया अपना मोबाइल नंबर बताइए।",
        "आप सैलरीड हैं या सेल्फ एम्प्लॉयड?",
        "पिछले तीन महीनों की पे स्लिप चाहिए।",
        "जीएसटी रिटर्न और बिज़नेस के डॉक्यूमेंट चाहिए।",
        "इंटरेस्ट रेट आठ प्रतिशत से शुरू होता है।",
        "एक्ज़ैक्ट रेट एलिजिबिलिटी पर निर्भर करेगा।",
        "ईएमआई कितनी बनेगी, यह लोन अमाउंट पर निर्भर करता है।",
        "आधार नंबर फोन पर शेयर न करें।",
        "ऑफिसर आपको सिक्योर लिंक भेजेगा।",
        "आपका होम लोन ट्रांसफर हो सकता है।",
        "प्रॉपर्टी के पेपर्स तैयार रखिए।",
        "हमारे ऑफिसर आपको कॉल करेंगे।",
        "Gruhfin से बात करने के लिए धन्यवाद।",
    ],
    "mixed": [
        "Namaste, Gruhfin में आपका स्वागत है।",
        "Aap अपना नाम बताइए।",
        "Aapko किस तरह ka loan chahiye?",
        "Kya aap home loan के लिए पूछ रहे हैं?",
        "Aapko कितना loan amount chahiye?",
        "Pachis lakh minimum loan amount है।",
        "Company aapse contact करेगी।",
        "Kripya अपना mobile number बताइए।",
        "Aap salaried हैं ya self employed?",
        "Last three months ki pay slip चाहिए।",
        "GST return aur business ke documents चाहिए।",
        "Interest rate eight percent se शुरू होता है।",
        "Exact rate eligibility par depend करेगा।",
        "EMI kitni बनेगी, yeh loan amount par depend karta hai.",
        "Aadhaar number phone par share na करें।",
        "Officer aapko secure link भेजेगा।",
        "Aapka home loan transfer हो सकता है।",
        "Property ke papers तैयार रखिए।",
        "Hamare officer aapko call करेंगे।",
        "Gruhfin se baat karne ke liye धन्यवाद।",
    ],
}
TEMPERATURES = (0.3, 0.4, 0.5)


def render(api: str, text: str, temperature: float) -> bytes:
    request = urllib.request.Request(
        f"{api.rstrip('/')}/tts",
        data=json.dumps({"text": text, "temperature": temperature}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=240) as response:
        if response.status != 200:
            raise RuntimeError(f"TTS returned HTTP {response.status}")
        return response.read()


def render_knobs(api: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    grid = [(sentence_no, text, penalty, temperature)
            for sentence_no, text in enumerate(SCRIPTS["roman"][:10], start=1)
            for penalty in (1.0, 1.1, 1.2)
            for temperature in (0.4, 0.8)]
    random.SystemRandom().shuffle(grid)
    key_rows = []
    for clip_no, (sentence_no, text, penalty, temperature) in enumerate(grid, start=1):
        filename = f"clip_{clip_no:03d}.wav"
        request = urllib.request.Request(
            f"{api.rstrip('/')}/tts",
            data=json.dumps({"text": text, "temperature": temperature,
                             "repetition_penalty": penalty}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=240) as response:
            if response.status != 200:
                raise RuntimeError(f"TTS returned HTTP {response.status} for {filename}")
            (out / filename).write_bytes(response.read())
        key_rows.append({"clip": filename, "source_sentence_no": sentence_no,
                         "temperature": temperature, "repetition_penalty": penalty,
                         "text": text})
        print(f"Rendered {filename}")
    key_path = out / "knobs_key.csv"
    with key_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["clip", "source_sentence_no", "temperature", "repetition_penalty", "text"])
        writer.writeheader()
        writer.writerows(key_rows)
    print(f"Rendered {len(key_rows)} blinded clips; key saved separately at {key_path}.")


def render_word(api: str, out: Path, repetition_penalty: float = 1.0,
                temperature: float = 0.4) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sentences = (
        "Aap apna naam bataiye.",
        "Kripya apna mobile number bataiye.",
        "Kripya apna naam bataiye.",
    )
    variants = ("bataiye", "batayiye", "bataaiye", "bata iye", "bataye")
    grid = [(sentence_no, sentence.replace("bataiye", spelling), spelling)
            for sentence_no, sentence in enumerate(sentences, start=1)
            for spelling in variants]
    random.SystemRandom().shuffle(grid)
    key_rows = []
    for clip_no, (sentence_no, text, spelling) in enumerate(grid, start=1):
        filename = f"word_{clip_no:03d}.wav"
        request = urllib.request.Request(
            f"{api.rstrip('/')}/tts",
            data=json.dumps({"text": text, "temperature": temperature,
                             "repetition_penalty": repetition_penalty}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=240) as response:
            if response.status != 200:
                raise RuntimeError(f"TTS returned HTTP {response.status} for {filename}")
            (out / filename).write_bytes(response.read())
        key_rows.append({"clip": filename, "source_sentence_no": sentence_no,
                         "spelling": spelling, "temperature": temperature,
                         "repetition_penalty": repetition_penalty, "text": text})
        print(f"Rendered {filename}")
    key_path = out / "word_key.csv"
    with key_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["clip", "source_sentence_no", "spelling",
                                                "temperature", "repetition_penalty", "text"])
        writer.writeheader()
        writer.writerows(key_rows)
    print(f"Rendered {len(key_rows)} blinded word clips; key saved separately at {key_path}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=("standard", "knobs", "word"), default="standard")
    parser.add_argument("--api", default="http://localhost:9003")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "out")
    args = parser.parse_args()
    if args.mode == "knobs":
        render_knobs(args.api, args.out)
        return
    if args.mode == "word":
        render_word(args.api, args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "manifest.csv"
    rows = []
    for script_name, sentences in SCRIPTS.items():
        for index, sentence in enumerate(sentences, start=1):
            for temperature in TEMPERATURES:
                filename = f"{script_name}_{index:02d}_t{str(temperature).replace('.', '')}.wav"
                audio = render(args.api, sentence, temperature)
                with (args.out / filename).open("wb") as audio_file:
                    audio_file.write(audio)
                rows.append({"script": script_name, "sentence_no": index,
                             "temperature": temperature, "text": sentence,
                             "file": filename, "bad_sentence": ""})
                print(json.dumps({"script": script_name, "sentence_no": index,
                                  "temperature": temperature, "file": filename}, ensure_ascii=False))
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["script", "sentence_no", "temperature", "text", "file", "bad_sentence"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Rendered {len(rows)} WAV variants from {sum(map(len, SCRIPTS.values()))} fixed sentences. Listen and mark bad_sentence as yes/no in {manifest}.")


if __name__ == "__main__":
    main()
