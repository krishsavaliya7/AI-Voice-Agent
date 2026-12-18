import re
import unicodedata

_SMALL = ["zero", "one", "two", "three", "four", "five", "six", "seven",
          "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
          "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
         60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety"}
_UNITS = {"lakh": "lakh", "lakhs": "lakh", "lac": "lakh", "lacs": "lakh"}


def _spell_integer(value: int) -> str:
    if value < len(_SMALL):
        return _SMALL[value]
    if value in _TENS:
        return _TENS[value]
    if 20 < value < 100:
        tens, ones = divmod(value, 10)
        return f"{_TENS[tens * 10]} {_SMALL[ones]}" if ones else _TENS[tens * 10]
    if value < 1000:
        hundreds, remainder = divmod(value, 100)
        suffix = f" {_spell_integer(remainder)}" if remainder else ""
        return f"{_SMALL[hundreds]} hundred{suffix}"
    return " ".join(_SMALL[int(digit)] for digit in str(value))


def _spell_number(match: re.Match) -> str:
    value = int(match.group(1))
    unit = _UNITS.get((match.group(2) or "").lower(), "")
    return f"{_spell_integer(value)} {unit}".strip()


def prepare_tts_text(text: str, max_words: int = 12) -> list[str]:
    if max_words < 1:
        raise ValueError("max_words must be at least one")
    sentences = re.split(r"(?<=[.!?।])\s+|[.!?।]+$", text.strip())
    chunks = []
    for sentence in filter(None, sentences):
        sentence = re.sub(r"\bEMI\b", "E M I", sentence, flags=re.IGNORECASE)
        sentence = re.sub(r"(?<!\w)(\d+)\s*लाख(?=\W|$)",
                          lambda match: f"{_spell_integer(int(match.group(1)))} lakh", sentence)
        sentence = re.sub(r"(?<!\w)(\d+)\s*(lakh|lakhs|lac|lacs)?(?=\W|$)",
                          _spell_number, sentence, flags=re.IGNORECASE)
        sentence = sentence.replace("%", " percent ")
        sentence = "".join(" " if unicodedata.category(char).startswith("P") else char
                            for char in sentence)
        sentence = re.sub(r"[^\w\s\u0900-\u097f]", " ", sentence, flags=re.UNICODE)
        words = re.sub(r"\s+", " ", sentence).strip().split()
        for start in range(0, len(words), max_words):
            chunks.append(" ".join(words[start:start + max_words]))
    return chunks
