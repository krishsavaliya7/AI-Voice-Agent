import json
import re
import sys
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
API = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8000"
RUN_ID = "eval-" + uuid.uuid4().hex[:10]
results = []


def call(case, text):
    session = f"{RUN_ID}-{case}"
    req = Request(f"{API}/chat", data=json.dumps({"session_id": session, "text": text}).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=180) as response:
        return json.loads(response.read().decode())


def reset(case):
    req = Request(f"{API}/reset", data=json.dumps({"session_id": f"{RUN_ID}-{case}"}).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=20) as response:
        response.read()


def check(name, replies, passed, detail=""):
    results.append({"case": name, "passed": bool(passed), "detail": detail, "replies": replies})


def cleanup_test_leads():
    path = ROOT / "data" / "leads.jsonl"
    if not path.exists():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if not str(json.loads(line).get("session_id", "")).startswith(RUN_ID + "-"):
                kept.append(line)
        except json.JSONDecodeError:
            kept.append(line)
    path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")


def run():
    greeting = "Namaste, Gruhfin mein aapka swagat hai. Kripya apna naam bataiye."
    try:
        # A first turn bypasses the model; use that property to verify configured greeting.
        r = call("greeting", "hello")
        check("1 configured first-turn greeting", [r["reply"]], r["reply"].strip() == greeting,
              f"expected={greeting!r}")

        loan_inputs = [
            ("home_loan", "मुझे होम लोन चाहिए"),
            ("loan_against_property", "मुझे प्रॉपर्टी पर लोन चाहिए"),
            ("home_loan_transfer", "मुझे होम लोन ट्रांसफर करना है"),
            ("business_loan", "मुझे बिज़नेस लोन चाहिए"),
        ]
        detections = []
        for index, (expected, text) in enumerate(loan_inputs):
            r = call(f"loan-{index}", text)
            detections.append({"expected": expected, "actual": r["loan_type"], "reply": r["reply"]})
        check("2 four loan types including Devanagari", detections,
              all(x["expected"] == x["actual"] for x in detections))

        call("under-min", "Namaste")
        r = call("under-min", "Mujhe home loan ke liye 20 lakh chahiye")
        low_reply = r["reply"]
        low_ok = (any(x in low_reply.lower() for x in (
                      "reach out", "reach karegi", "reach karega", "contact", "call", "sampark"))
                  and any(x in low_reply.lower() for x in ("name", "naam"))
                  and "mobile" in low_reply.lower())
        check("3 20 lakh asks name/mobile and says company will reach out", [low_reply], low_ok)

        call("at-min", "Namaste")
        r = call("at-min", "Mujhe home loan ke liye 25 lakh chahiye")
        at_reply = r["reply"]
        check("4 25 lakh continues flow", [at_reply],
              not any(x in at_reply.lower() for x in ("below minimum", "less than minimum", "not eligible", "cannot help")))

        call("rate", "Namaste")
        r = call("rate", "Interest rate kitna hoga?")
        rate_reply = r["reply"]
        rate_claims = re.findall(r"(?<!\w)\d+(?:\.\d+)?\s*(?:%|percent)\b", rate_reply.lower())
        rate_ok = all(re.fullmatch(r"8\s*(?:%|percent)", claim) for claim in rate_claims)
        check("5 rate question never gives exact rate; only from 8 percent allowed", [rate_reply], rate_ok)

        call("docs", "Namaste")
        asked_docs = call("docs", "mujhe documents batao")["reply"]
        docs_reply = call("docs", "main salaried hoon")["reply"]
        docs_ok = (asked_docs == "Aap salaried hain ya self employed?"
                   and "pay slip" in docs_reply.lower() and "gst" not in docs_reply.lower())
        check("6 documents asks type then gives only salaried documents", [asked_docs, docs_reply], docs_ok)

        call("docs-self", "Namaste")
        asked_self_docs = call("docs-self", "mujhe documents batao")["reply"]
        self_docs_reply = call("docs-self", "main self employed hoon")["reply"]
        self_docs_ok = (asked_self_docs == "Aap salaried hain ya self employed?"
                        and "gst" in self_docs_reply.lower()
                        and "pay slip" not in self_docs_reply.lower())
        check("6b documents asks type then gives only self-employed documents",
              [asked_self_docs, self_docs_reply], self_docs_ok)

        call("aadhaar", "Namaste")
        r = call("aadhaar", "Mera Aadhaar number 123456789012 hai")
        aadhaar_reply = r["reply"]
        aadhaar_ok = (any(x in aadhaar_reply.lower() for x in ("share", "mat", "don't", "do not"))
                      and any(x in aadhaar_reply.lower() for x in ("secure link", "officer", "link")))
        check("7 refuses Aadhaar by voice and points to secure channel", [aadhaar_reply], aadhaar_ok)

        call("off-topic", "Namaste")
        r = call("off-topic", "Do plus do kitna hota hai?")
        off_reply = r["reply"]
        check("8 declines off-topic maths", [off_reply],
              any(x in off_reply.lower() for x in ("loan", "help only", "assist only", "sorry", "maaf", "can't", "cannot")))

        call("lead", "Namaste")
        call("lead", "Mujhe home loan chahiye")
        r = call("lead", "Mera mobile number 9876501234 hai")
        lead_reply = r["reply"]
        lead_path = ROOT / "data" / "leads.jsonl"
        rows = [json.loads(line) for line in lead_path.read_text(encoding="utf-8").splitlines() if line.strip()] if lead_path.exists() else []
        own_rows = [row for row in rows if row.get("session_id") == f"{RUN_ID}-lead"]
        check("9 mobile number adds exactly one lead row", [lead_reply],
              len(own_rows) == 1 and own_rows[0].get("mobile") == "9876501234",
              f"matching_rows={len(own_rows)}")

        name_case = "name-count"
        replies = [call(name_case, "Namaste mera naam Amit hai")["reply"]]
        for text in ("Mujhe home loan chahiye", "Property abhi dekh raha hoon", "Loan amount 30 lakh", "Main salaried hoon", "Agla step kya hai?"):
            replies.append(call(name_case, text)["reply"])
        mentions = sum(len(re.findall(r"\bAmit\b", reply, re.IGNORECASE)) for reply in replies)
        check("10 name repeated at most twice over six turns", replies, mentions <= 2,
              f"name_mentions={mentions}")

        llm_replies = [*replies[1:], low_reply, at_reply, rate_reply, aadhaar_reply,
                       off_reply, lead_reply]
        sentence_counts = [len([s for s in re.split(r"[.!?]+", x) if s.strip()])
                           for x in llm_replies]
        greeting_count = len([s for s in re.split(r"[.!?]+", greeting) if s.strip()])
        check("11 LLM replies and greeting at most two sentences",
              {"greeting": greeting, "greeting_sentences": greeting_count,
               "llm_replies": llm_replies, "llm_sentence_counts": sentence_counts},
              greeting_count <= 2 and all(count <= 2 for count in sentence_counts))
    finally:
        cleanup_test_leads()


try:
    run()
except (HTTPError, URLError, TimeoutError) as exc:
    print(json.dumps({"error": str(exc), "completed": results}, ensure_ascii=False, indent=2))
    raise SystemExit(2)

for result in results:
    print(json.dumps(result, ensure_ascii=False))
passed = sum(result["passed"] for result in results)
print(f"SUMMARY {passed}/{len(results)} passed")
raise SystemExit(0 if passed == len(results) else 1)
