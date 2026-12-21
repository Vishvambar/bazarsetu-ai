"""
BazarSetu V3.0 - System 3 Deterministic Unit & Price Normalizer.
Always runs as a post-processing pass on top of any VoiceExtractor.
Handles English, Hindi (Devanagari & transliterated), and Marathi units.
"""

from __future__ import annotations

import re
from typing import Optional

from system3.schemas import NormalizedQuantity, VoiceIntelligenceOutput

_NUMBER_WORDS = {
    "one": 1.0,
    "ek": 1.0,
    "एक": 1.0,
    "two": 2.0,
    "do": 2.0,
    "don": 2.0,
    "दो": 2.0,
    "दोन": 2.0,
    "three": 3.0,
    "teen": 3.0,
    "tin": 3.0,
    "तीन": 3.0,
    "four": 4.0,
    "char": 4.0,
    "चार": 4.0,
    "five": 5.0,
    "paanch": 5.0,
    "panch": 5.0,
    "पांच": 5.0,
    "पाच": 5.0,
    "six": 6.0,
    "chhe": 6.0,
    "saha": 6.0,
    "seven": 7.0,
    "saat": 7.0,
    "sat": 7.0,
    "eight": 8.0,
    "aath": 8.0,
    "ath": 8.0,
    "nine": 9.0,
    "nau": 9.0,
    "nav": 9.0,
    "ten": 10.0,
    "das": 10.0,
    "daha": 10.0,
    "hundred": 100.0,
    "sau": 100.0,
    "shambhar": 100.0,
}

# Ordered from most specific compound phrases to general numeric patterns
_FRACTIONAL_WEIGHT_PATTERNS = [
    (re.compile(r"\b(?:pav|paav|quarter)\s*(?:kilo|kg|kilogram)\b|पाव\s*किलो", re.IGNORECASE), 250.0, "g"),
    (re.compile(r"\b(?:half|adha|aadha|ardha)\s*(?:kilo|kg|kilogram)\b|आधा\s*किलो|अर्धा\s*किलो", re.IGNORECASE), 500.0, "g"),
    (re.compile(r"\b(?:sava|sawwa)\s*(?:kilo|kg|kilogram)\b|सव्वा\s*किलो|सवा\s*किलो", re.IGNORECASE), 1250.0, "g"),
    (re.compile(r"\b(?:dedh|deedh|did)\s*(?:kilo|kg|kilogram)\b|डेढ़\s*किलो|दीड\s*किलो", re.IGNORECASE), 1500.0, "g"),
    (re.compile(r"\b(?:dhai|adi|adich)\s*(?:kilo|kg|kilogram)\b|ढाई\s*किलो|अडीच\s*किलो", re.IGNORECASE), 2500.0, "g"),
]

_NUMERIC_WEIGHT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(kg|kilo|kilogram|kilograms|g|gm|gms|gram|grams|किलो|ग्राम)(?=\s|$|[.,;!?])",
    re.IGNORECASE,
)

_DIMENSIONS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)(?:\s*[x×*]\s*(\d+(?:\.\d+)?))?\s*(inch|inches|in|cm|mm|m|meter|meters|इंच|सेमी)?",
    re.IGNORECASE,
)

_DAYS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(days?|din|divas|दिन|दिवस|weeks?|hafte|hafta|सप्ताह|हफ्ता|हफ्ते|आठवडे)(?=\s|$|[.,;!?])",
    re.IGNORECASE,
)

_WORD_DAYS_RE = re.compile(
    r"(?<!\w)(ek|do|don|teen|char|paanch|panch|one|two|three|four|five|six|seven|eight|nine|ten|एक|दो|दोन|तीन|चार|पांच|पाच)\s*(days?|din|divas|weeks?|hafte|hafta|दिन|दिवस|सप्ताह|हफ्ता|हफ्ते|आठवडे)(?=\s|$|[.,;!?])",
    re.IGNORECASE,
)

_PRICE_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*(\d+(?:,\d+)*(?:\.\d+)?)|(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:rupees|rupaye|rupaiye|rs\.?|inr|रुपये|रुपए)(?=\s|$|[.,;!?])",
    re.IGNORECASE,
)


def parse_weight_or_quantity(text: str) -> Optional[NormalizedQuantity]:
    if not text:
        return None
    for pat, grams, unit in _FRACTIONAL_WEIGHT_PATTERNS:
        m = pat.search(text)
        if m:
            return NormalizedQuantity(
                value=grams,
                unit=unit,
                raw_text=m.group(0).strip(),
                normalized_grams=grams,
            )

    m = _NUMERIC_WEIGHT_RE.search(text)
    if m:
        val = float(m.group(1))
        raw_unit = m.group(2).lower()
        if raw_unit in {"kg", "kilo", "kilogram", "kilograms", "किलो"}:
            return NormalizedQuantity(
                value=val,
                unit="kg",
                raw_text=m.group(0).strip(),
                normalized_grams=round(val * 1000.0, 2),
            )
        return NormalizedQuantity(
            value=val,
            unit="g",
            raw_text=m.group(0).strip(),
            normalized_grams=round(val, 2),
        )
    return None


def parse_dimensions(text: str) -> Optional[str]:
    if not text:
        return None
    m = _DIMENSIONS_RE.search(text)
    if not m:
        return None
    dims = [m.group(1), m.group(2)]
    if m.group(3):
        dims.append(m.group(3))
    unit = (m.group(4) or "inch").lower()
    if unit in {"in", "inches", "इंच"}:
        unit = "inch"
    elif unit in {"सेमी"}:
        unit = "cm"
    elif unit in {"m", "meter", "meters"}:
        unit = "m"
    return f"{'x'.join(dims)} {unit}"


def parse_production_days(text: str) -> Optional[float]:
    if not text:
        return None
    m = _DAYS_RE.search(text)
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit.startswith("week") or unit.startswith("haft") or unit in {"सप्ताह", "आठवडे"}:
            return round(val * 7.0, 1)
        return round(val, 1)

    mw = _WORD_DAYS_RE.search(text)
    if mw:
        val = _NUMBER_WORDS.get(mw.group(1).lower())
        unit = mw.group(2).lower()
        if val is not None:
            if unit.startswith("week") or unit.startswith("haft") or unit in {"सप्ताह", "हफ्ता", "हफ्ते", "आठवडे"}:
                return round(val * 7.0, 1)
            return round(val, 1)
    return None


def parse_seller_cost_inr(text: str) -> Optional[float]:
    if not text:
        return None
    m = _PRICE_RE.search(text)
    if not m:
        return None
    raw_num = (m.group(1) or m.group(2) or "").replace(",", "")
    try:
        return float(raw_num)
    except ValueError:
        return None


def normalize_voice_attributes(
    output: VoiceIntelligenceOutput,
    transcript: str,
) -> VoiceIntelligenceOutput:
    """Deterministic post-processing pass on top of any VoiceExtractor output."""
    parsed_weight = parse_weight_or_quantity(transcript)
    parsed_dims = parse_dimensions(transcript)
    parsed_days = parse_production_days(transcript)
    parsed_cost = parse_seller_cost_inr(transcript)

    updates = {}
    if parsed_weight is not None:
        updates["weight_or_quantity"] = parsed_weight
    if parsed_dims is not None and not output.dimensions:
        updates["dimensions"] = parsed_dims
    if parsed_days is not None and output.production_time_days is None:
        updates["production_time_days"] = parsed_days
    if parsed_cost is not None and output.seller_cost_inr is None:
        updates["seller_cost_inr"] = parsed_cost

    if not updates:
        return output
    return output.model_copy(update=updates)

