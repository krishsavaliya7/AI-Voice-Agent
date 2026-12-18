"""Agent behaviour: prompt from config/agent.toml, loan-type detection, lead capture."""

import json
import logging
import os
import re
import time
import tomllib
from pathlib import Path

log = logging.getLogger("agent")

CONFIG_PATH = Path(os.getenv("AGENT_CONFIG", "/app/config/agent.toml"))
LEADS_PATH = Path(os.getenv("LEADS_FILE", "/data/leads.jsonl"))

# Fixed rules. The company config fills the numbers; it cannot remove these rules.
RULES = (
    "You are the voice assistant of {company}, an Indian loan company. "
    "The caller speaks Hinglish. Reply in romanized Hinglish or English, never Devanagari. "
    "Keep every reply to two short sentences, because it is read aloud.\n"
    "Services: {services}. Help only with these loans. Politely decline anything else.\n"
    "Call flow: the caller has already been greeted and asked their name. "
    "Next ask which loan they need, then follow the loan script below. "
    "Once the loan is chosen, say that PAN and Aadhaar will be collected through a secure "
    "link or by our officer, and ask for their mobile number. "
    "After the mobile number, say an officer will call them.\n"
    "Use the caller's name rarely: once after hearing it and once at the end. "
    "Never put the name in every sentence.\n"
    "Loan amount: the minimum is {min_loan} lakh rupees. If the caller wants less, say the "
    "company will reach out to them, and take their name and mobile number.\n"
    "Interest: rates start from {rate} percent and the exact rate depends on eligibility. "
    "Never state any exact rate, EMI, fee, eligibility result or approval.\n"
    "Never ask the caller to say Aadhaar or PAN numbers aloud. "
    "If they start to, stop them and say the officer will share a secure link.\n"
    "Documents are for reference only. Share them only when asked.\n"
    "Do not give legal or tax advice. If the request is unclear, ask the caller to repeat it. "
    "/no_think"
)

_cache = {"mtime": None, "cfg": None}
_saved: set = set()

_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def validate(cfg: dict) -> None:
    """Fail loud on a broken config instead of running with a half-empty prompt."""
    for key in ("name", "min_loan_lakh", "rate_from_percent", "greeting"):
        if key not in cfg.get("company", {}):
            raise ValueError(f"agent.toml: [company] is missing '{key}'")
    for key in ("common", "salaried", "self_employed", "ask_type", "keywords",
                "salaried_keywords", "self_employed_keywords"):
        if key not in cfg.get("documents", {}):
            raise ValueError(f"agent.toml: [documents] is missing '{key}'")
    if not cfg.get("loan_types"):
        raise ValueError("agent.toml: add at least one [loan_types.<id>] block")
    for lid, lt in cfg["loan_types"].items():
        for key in ("label", "keywords", "script"):
            if key not in lt:
                raise ValueError(f"agent.toml: [loan_types.{lid}] is missing '{key}'")


def load_config() -> dict:
    mtime = CONFIG_PATH.stat().st_mtime
    if mtime != _cache["mtime"]:
        with CONFIG_PATH.open("rb") as fh:
            cfg = tomllib.load(fh)
        validate(cfg)
        _cache.update(mtime=mtime, cfg=cfg)
        log.info("agent config loaded from %s", CONFIG_PATH)
    return _cache["cfg"]


def detect_loan_type(text: str, cfg: dict) -> str | None:
    """Longest keyword wins, so 'home loan transfer' is not read as plain 'home loan'."""
    t = text.lower()
    best, best_len = None, 0
    for lid, lt in cfg["loan_types"].items():
        for kw in lt["keywords"]:
            if len(kw) > best_len and re.search(
                    rf"(?<!\w){re.escape(kw.lower())}(?!\w)", t):
                best, best_len = lid, len(kw)
    return best


def limit_sentences(text: str, n: int = 2) -> str:
    """Keep at most n sentences, splitting only at terminal punctuation boundaries."""
    if n <= 0:
        return ""
    sentences = re.split(r"(?<=[.!?।])(?=\s|$)\s*", text.strip())
    return " ".join(sentence.strip() for sentence in sentences[:n] if sentence.strip())


def _has_keyword(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(re.search(rf"(?<!\w){re.escape(keyword.lower())}(?!\w)", lowered)
               for keyword in keywords)


def _employment_group(text: str, docs: dict) -> str | None:
    salaried = _has_keyword(text, docs["salaried_keywords"])
    self_employed = _has_keyword(text, docs["self_employed_keywords"])
    if salaried and not self_employed:
        return "salaried"
    if self_employed and not salaried:
        return "self_employed"
    return None


_HINGLISH_NUMBERS = {
    "bis": 20, "pachis": 25, "pachchis": 25, "tees": 30, "chalis": 40,
    "pachaas": 50, "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90,
    "sau": 100,
}
_AMOUNT_NUMBER = r"(?:\d+(?:\.\d+)?|bis|pachis|pachchis|tees|chalis|pachaas|saath|sattar|assi|nabbe|sau)"
_AMOUNT_UNIT = r"(?:lakh|laakh|lac|lacs|crore|karod)"


def amount_in_lakh(text: str) -> float | None:
    """Return the last explicit digit or supported Hinglish amount in lakh units."""
    matches = re.findall(rf"(?<!\w)({_AMOUNT_NUMBER})\s*({_AMOUNT_UNIT})\b", text.lower())
    if not matches:
        return None
    number, unit = matches[-1]
    value = float(number) if re.fullmatch(r"\d+(?:\.\d+)?", number) else _HINGLISH_NUMBERS[number]
    return value * (100 if unit in ("crore", "karod") else 1)


def below_minimum_reply(text: str, cfg: dict) -> str | None:
    """Handle an explicit loan amount below the configured minimum."""
    minimum = cfg["company"]["min_loan_lakh"]
    amount = amount_in_lakh(text)
    if amount is None or amount >= minimum:
        return None
    amount_text = str(int(amount)) if amount.is_integer() else str(amount)
    return (f"{amount_text} lakh minimum {minimum} lakh se kam hai. "
            "Company aapse contact karegi; kripya apna naam aur mobile number batayein.")


def documents_reply(text: str, history: list[dict], cfg: dict) -> str | None:
    """Return the configured document answer after identifying employment type."""
    docs = cfg["documents"]
    group = None
    if _has_keyword(text, docs["keywords"]):
        group = _employment_group(text, docs)
        if group is None:
            for message in reversed(history):
                if message["role"] == "user":
                    group = _employment_group(message["content"], docs)
                    if group:
                        break
        if group is None:
            return docs["ask_type"]
    elif (history and history[-1]["role"] == "assistant"
          and history[-1]["content"].strip() == docs["ask_type"]):
        group = _employment_group(text, docs)

    if group is None:
        return None
    return f"{docs[group]} {docs['common']}"


def build_prompt(cfg: dict, loan_id: str | None) -> str:
    co, docs = cfg["company"], cfg["documents"]
    services = ", ".join(lt["label"] for lt in cfg["loan_types"].values())
    parts = [
        RULES.format(company=co["name"], services=services,
                     min_loan=co["min_loan_lakh"], rate=co["rate_from_percent"]),
        "Documents for soft approval.\n"
        f"Common: {docs['common']}\n"
        f"Salaried: {docs['salaried']}\n"
        f"Self employed: {docs['self_employed']}",
    ]
    if loan_id:
        lt = cfg["loan_types"][loan_id]
        parts.append(f"The caller wants a {lt['label']}. Loan script:\n{lt['script'].strip()}")
    else:
        parts.append("The caller has not chosen a loan yet. Ask which loan they need.")
    return "\n\n".join(parts)


def find_mobile(text: str) -> str | None:
    """Indian mobile from a transcript. 12-digit Aadhaar must not match."""
    t = re.sub(r"[\s\-,.]", "", text.translate(_DIGITS))
    m = re.search(r"(?<!\d)(?:\+?91|0)?([6-9]\d{9})(?!\d)", t)
    return m.group(1) if m else None


def save_lead(session_id: str, mobile: str, loan_id: str | None, history: list) -> None:
    key = (session_id, mobile)
    if key in _saved:
        return
    row = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "session_id": session_id,
           "mobile": mobile, "loan_type": loan_id,
           "caller_said": [m["content"] for m in history if m["role"] == "user"]}
    try:
        LEADS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LEADS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        log.exception("could not save lead to %s", LEADS_PATH)
        return
    _saved.add(key)
    log.info("lead saved: session=%s loan=%s", session_id, loan_id)
