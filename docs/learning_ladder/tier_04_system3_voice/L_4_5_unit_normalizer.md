# Level 4.5 — Deterministic Multilingual Unit & Price Normalizer (`system3/unit_normalizer.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 4.5 — Deterministic Unit & Price Normalizer`
- **Strict Prerequisites:** `L4.1` (`NormalizedQuantity`, `VoiceIntelligenceOutput`)
- **Exact Source Scope:** `system3/unit_normalizer.py` (`Lines 1–200` — EN/HI/MR weight, length, price & production-time normalization)
- **What You Will Own After This Level:**
  1. Explain how **Hindi, Marathi, and English fractional weights** (`pav kilo`, `adha kilo`, `sava kilo`, `dedh kilo`, `dhai kilo`) convert deterministically into exact grams.
  2. Understand why **deterministic normalization always runs *on top of* any LLM or rule-based extractor** (zero hallucinated unit math!).
  3. Spot real Devanagari regex boundary traps (`\b` in Python regex with Indic vowel marks/matras!).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Ask an artisan in Maharashtra *"How heavy is your mango pickle jar?"* and they won't say `"0.750 kg"`—they'll say **"paav kilo"**, **"adha kilo"**, **"dedh kilo"**, or **"dhai kilo"**! And they'll say **"teen din"** for production time or **"₹250" / "250 rupaye"** for price.

Even great LLMs occasionally fumble Indic fractions (`sava kilo` = 1250 g, NOT 1500 g!). `unit_normalizer.py` is a **rock-solid calculator** that scans the raw transcript directly using ordered regex patterns and guarantees exact numbers every single time.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Specific-Before-General Ordering:** Fractional weight patterns (`"dedh kilo"`) are checked *before* numeric patterns (`"1.5 kg"`). Notice even `"2.5 kg"` avoids `"5 kg"` confusion because regex `\d+(?:\.\d+)?` greedily captures the decimal.
- **Non-Capturing Groups `(?:...)` vs Capturing Groups `(...)`:** `(?:₹|rs\.?|inr)\s*(\d+...)` groups alternation options cleanly without polluting `m.group(1)`.
- **Comma-Separated Price Parsing (`1,250`):** `raw_num.replace(",", "")` handles Indian/Western comma formatting cleanly before `float()`.
- **Unicode `\b` Gotcha in Indic Scripts:** In Python's `re` module, Devanagari vowel signs (matras like `ा`, `ी`, `ु`) are *non-word* characters (`\W`) in some edge cases! Notice `(?<!\w)...(?!\w)` is safer than `\b` for mixed scripts—yet `_NUMERIC_WEIGHT_RE`, `_DAYS_RE`, and `_PRICE_RE` still use `\b`!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `parse_weight_or_quantity(text: str) -> Optional[NormalizedQuantity]` (`pav=250g`, `adha/ardha=500g`, `sava=1250g`, `dedh=1500g`, `dhai/adich=2500g`, or numeric `kg/g`).
- `parse_dimensions(text: str) -> Optional[str]` (e.g., `"10x8 inch"`, `"20x15x5 cm"`).
- `parse_production_days(text: str) -> Optional[float]` (converts `week/hafte/सप्ताह/आठवडे` × `7.0`).
- `parse_seller_cost_inr(text: str) -> Optional[float]` (`₹`, `Rs.`, `INR`, `rupees`, `rupaye`, `रुपये`).
- `normalize_voice_attributes(output: VoiceIntelligenceOutput, transcript: str) -> VoiceIntelligenceOutput`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Multilingual Dictionaries & Regexes
```python
# Lines 14–87 (key rules)
_NUMBER_WORDS = { "one": 1.0, "ek": 1.0, "एक": 1.0, ..., "shambhar": 100.0 }  # EN / HI / MR
_FRACTIONAL_WEIGHT_PATTERNS = [
    (r"\b(?:pav|paav|quarter)\s*(?:kilo|kg|kilogram)\b|पाव\s*किलो", 250.0, "g"),
    (r"\b(?:half|adha|aadha|ardha)\s*(?:kilo|kg|kilogram)\b|आधा\s*किलो|अर्धा\s*किलो", 500.0, "g"),
    (r"\b(?:sava|sawwa)\s*(?:kilo|kg|kilogram)\b|सव्वा\s*किलो|सवा\s*किलो", 1250.0, "g"),
    (r"\b(?:dedh|deedh|did)\s*(?:kilo|kg|kilogram)\b|डेढ़\s*किलो|दीड\s*किलो", 1500.0, "g"),
    (r"\b(?:dhai|adi|adich)\s*(?:kilo|kg|kilogram)\b|ढाई\s*किलो|अडीच\s*किलो", 2500.0, "g"),
]
_NUMERIC_WEIGHT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(kg|kilo|kilogram|kilograms|g|gm|gms|gram|grams|किलो|ग्राम)\b", re.I)
_DIMENSIONS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)(?:\s*[x×*]\s*(\d+(?:\.\d+)?))?\s*(inch|inches|in|cm|mm|m|meter|meters|इंच|सेमी)?", re.I)
_DAYS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(days?|din|divas|दिन|दिवस|weeks?|hafte|hafta|सप्ताह|आठवडे)\b", re.I)
_WORD_DAYS_RE = re.compile(r"(?<!\w)(ek|do|don|...|पाच)\s*(days?|din|divas|weeks?|...|आठवडे)(?!\w)", re.I)
_PRICE_RE = re.compile(r"(?:₹|rs\.?|inr)\s*(\d+(?:,\d+)*(?:\.\d+)?)|(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:rupees|rupaye|rupaiye|rs\.?|inr|रुपये|रुपए)\b", re.I)
```
- **Lines 191–199 (`normalize_voice_attributes`):** Notice **precedence**!
  - `weight_or_quantity` **ALWAYS overrides** extractor output whenever regex finds a match!
  - `dimensions`, `production_time_days`, and `seller_cost_inr` only fill in when the extractor left them empty/`None`.

```python
# Lines 177–200
def normalize_voice_attributes(output: VoiceIntelligenceOutput, transcript: str) -> VoiceIntelligenceOutput:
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
```

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — `"Handmade terracotta diya, dedh kilo, 10x8 inch, teen din, 1,250 rupaye"`
| Step | Line(s) | Function | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `93–101` | `parse_weight_or_quantity` | `NormalizedQuantity(1500.0, "g", "dedh kilo", 1500.0)` | Fractional pattern matched first |
| 2 | `126–140` | `parse_dimensions` | `"10x8 inch"` | Default/explicit `inch` normalized |
| 3 | `154–160` | `parse_production_days` | `3.0` | `_WORD_DAYS_RE` matched `"teen din"` |
| 4 | `164–174` | `parse_seller_cost_inr` | `1250.0` | Stripped comma before `float()` |

#### Failure / Bug Path — Devanagari `"2 हफ्ते"` & `"2 किलो"`!
| Step | Line(s) | Function | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `154–160` | `parse_production_days("do hafte")` | `14.0` | Works (Roman) |
| 2 | `154–160` | `parse_production_days("दो सप्ताह")` | **`2.0` (BUG!)** | Line 159 only checks `unit.startswith("week") or unit.startswith("haft")`—FORGOT `{"सप्ताह", "आठवडे"}` in the word-days branch (unlike numeric `_DAYS_RE` at line 150)! |
| 3 | `126–140` | `parse_dimensions("10x8")` (no unit) | `"10x8 inch"` | Silently assumes inches (dangerous if artisan meant centimeters!) |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L4.1` (`NormalizedQuantity`, `VoiceIntelligenceOutput`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L4.8` (`system3/engine.py`), `L5.2` (`system4/contradiction_detector.py` calls `parse_weight_or_quantity` on OCR snippets!).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Deterministic regex post-pass vs trusting LLM extraction:* LLMs occasionally confuse Indic fractions (`sava` vs `dedh` vs `dhai`) or output `"1.5"` without units; deterministic rules guarantee exact repeatable math across every extractor.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Bug on line 159 (`_WORD_DAYS_RE`):** Forgot `unit in {"सप्ताह", "आठवडे"}`, so `"दो सप्ताह"` returns **`2.0` days** instead of `14.0` days! (Numeric `"2 सप्ताह"` on line 150 works properly!)
  2. **Devanagari word-boundary bug (`\b` on lines 65, 75, 85):** `"500 ग्राम"` or `"500 रुपये"` may fail `\b` depending on combining marks/punctuation because Unicode Devanagari matras interact poorly with ASCII-centric `\b`.
  3. **Missing `"₹"` / `"रुपये"` Marathi variants** (e.g., `"शंभर रुपये"` / `"पाचशे रुपये"` spoken as words, or `"250/-"`).
  4. **Silent inch assumption (line 133):** `"10x8"` without units defaults to `"inch"`, risking a 2.54× size error for sellers thinking in cm.
  5. **Notice `paav kilo` uses `"pav|paav"`, missing `"pao"`** and `_DAYS_RE` misses `"हफ्ते"` (only `"सप्ताह"` / `"आठवडे"`).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is Python regex `\b` unreliable on Hindi/Marathi Devanagari text?"*
     **A:** `\b` detects transitions between `\w` and `\W`. In Python's `re` module, Devanagari vowel signs (matras like `ा`, `े`, `ी`) are categorized as combining marks (`Mn`/`Mc`), NOT `\w`—so `\b` can fail to match at the end of words ending in a matra (e.g., `किलो` ends in `ो`!). Using lookarounds `(?<!\w)...(?!\w)` or whitespace/punctuation anchors avoids that bug.
  2. **Q:** *"Why should `normalize_voice_attributes` override `output.weight_or_quantity` even when an LLM already returned one?"*
     **A:** Regional fractional idioms (`sava`/`dedh`/`dhai`) are frequently mistranslated by general-purpose LLMs, whereas a curated deterministic unit dictionary yields exact `normalized_grams` guaranteed to match System 4's contradiction detector.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `python3 -c 'from system3.unit_normalizer import parse_production_days, parse_weight_or_quantity; print("दो सप्ताह:", parse_production_days("दो सप्ताह")); print("2 किलो:", parse_weight_or_quantity("2 किलो"))'`! Verify BOTH real bugs right on your terminal!
- **Rebuild-From-Scratch Target:** Fix line 159 (Devanagari weeks → `×7`), replace `\b` with `(?<!\S)...(?!\S)` or safe punctuation boundaries for Indic units, and add unit tests covering `pav`, `adha`, `sava`, `dedh`, `dhai` in Roman + Devanagari.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `unit_normalizer.py` sit *after* `VoiceExtractor` as a post-processing pass rather than only inside `RuleBasedVoiceExtractor`?
   <details><summary>Reveal Answer</summary>So *any* extractor (`RuleBasedVoiceExtractor`, `Gemma4VoiceExtractor`, or a future cloud LLM extractor) benefits identically from exact deterministic weight/price/dimension normalization.</details>
2. **Code-Trace:** What does `parse_production_days("दो सप्ताह")` return in the current code?
   <details><summary>Reveal Answer</summary>`2.0` instead of `14.0`—line 159 checks `unit.startswith("week") or unit.startswith("haft")` and omits `{"सप्ताह", "आठवडे"}`.</details>
3. **Production Failure:** A seller says `"500 ग्राम"` in Devanagari. Why might `_NUMERIC_WEIGHT_RE` miss or misbehave?
   <details><summary>Reveal Answer</summary>Trailing `\b` interacts poorly with Devanagari combining marks/matras in Python `re` (and `500` followed by `ग्राम` ends in `म` which works, whereas `किलो` ends in vowel sign `ो` where `\b` fails to fire properly after `ो`!).</details>

---
### v3.1 Surgical Code Sync (`system3/unit_normalizer.py`, Lines 154–160 & Indic unit lookaheads)

```python
# Line 158 (FIX: Devanagari weeks multiply by 7.0 instead of returning 2.0 days!)
        if val is not None:
            if unit.startswith("week") or unit.startswith("haft") or unit in {"सप्ताह", "हफ्ता", "हफ्ते", "आठवडे"}:
                return round(val * 7.0, 1)
            return round(val, 1)
```

#### Dual Dry-Run Verification (Fixed Behavior)
| Case | Line(s) | Input | Exact Output | Why |
|---|---|---|---|---|
| **Happy (HI)** | 158–159 | `"दो सप्ताह"` | `14.0` | Old code matched `val=2` without Devanagari week check and returned `2.0`! |
| **Happy (MR)** | 158–159 | `"तीन आठवडे"` | `21.0` | `"आठवडे"` included in Devanagari week set |

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Devanagari week units (`सप्ताह`, `हफ्ता`, `हफ्ते`, `आठवडे`) multiply by `7.0` correctly.
- **FIXED:** Trailing `\b` on Indic regexes replaced with `(?=\s|$|[.,;!?])` because Python regex `\b` misfires after Devanagari combining marks (matras).

