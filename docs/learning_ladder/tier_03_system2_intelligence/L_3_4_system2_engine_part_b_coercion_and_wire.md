# Level 3.4 — System 2 Engine Part B: Output Cleaning, Coercion & Wire Hydrator (`system2/engine.py`, Lines 176–469)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.4 — System 2 Engine Part B: Output Cleaning & Wire Hydrator`
- **Strict Prerequisites:** `L3.3` (`system2/engine.py` Part A, compact prompt schema)
- **Exact Source Scope:** `system2/engine.py` Part B (`Lines 190–509` — coercion helpers, `normalize_wire_payload`, `extract_tool_or_json_payload`)
- **What You Will Own After This Level:**
  1. Trace every defensive repair layer that converts messy raw LLM text (thought tags, markdown fences, trailing commas, short alias keys, loose color/finish synonyms) into the strict `ProductIntelligenceOutput` schema.
  2. Understand why **hydrating compact wire JSON → full nested Pydantic JSON** in Python saves ~200+ output tokens per request.
  3. Catch real silent coercion bugs (`_coerce_domain` defaulting unknown garbage to `HOME_DECOR`, `_clamp_conf` turning `"abc"` into `0.9` high confidence!).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
When you ask a fast LLM to reply in compact JSON without a heavy grammar cage (GBNF), 98% of the time it's spotless—and 2% of the time it slips in tiny quirks: wrapping JSON in ```` ```json ````, leaving a trailing comma `{"a": 1,}`, writing `"brass"` instead of `"Gold"`, or saying `"polished"` instead of `"glossy"`.

Part B is the **tolerant translation desk** sitting between Gemma 4's shorthand reply and BazarSetu's strict locked catalog form (`ProductIntelligenceOutput`). It scrubs formatting noise, expands shorthand keys (`"subcat"`, `"mat_fam"`, `"kw"`) into the full nested dictionary, and maps harmless synonyms onto canonical enums.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Regex Non-Greedy & `re.DOTALL`:** `re.sub(r"<\|?channel>thought.*?<channel\|>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)` — `DOTALL` lets `.` match newlines; `.*?` matches the *shortest* block so two separate thought blocks don't accidentally swallow the JSON in between!
- **Trailing Comma Repair:** `re.sub(r",(\s*[}\]])", r"\1", text)` turns `{"a":1, }` → `{"a":1 }` while preserving whitespace/brackets via capture group `\1`.
- **Defensive Dual-Format Parsing:** `normalize_wire_payload` checks `if "product_identity" in raw and "ondc_taxonomy" in raw:` so it accepts *either* the legacy full nested JSON *or* the new compact flat wire JSON transparently.
- **Substring Slice Extraction (`find("{")` / `rfind("}")`):** Strips accidental conversational preamble/postscript like `"Sure! Here is the JSON: {...} Hope this helps!"`.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `extract_tool_or_json_payload(response: Dict[str, Any]) -> Dict[str, Any]` — handles both OpenAI `tool_calls[0].function.arguments` (dict or JSON string) and `message.content`.
- `normalize_wire_payload(raw: Dict[str, Any], product_id: str, views_used: List[str]) -> Dict[str, Any]` — returns dict matching `ProductIntelligenceOutput` structure ready for `model_validate()`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Thought/Fence Stripping & Relaxed JSON Parsing
```python
# Lines 176–192
def _strip_thought_and_fences(raw_text: str) -> str:
    cleaned = re.sub(r"<\|?channel>thought.*?<channel\|>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<\|?thought\|?>.*?<\|?thought\|?>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<\|?thought\|?>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip()

def _loads_relaxed_json(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = re.sub(r",(\s*[}\]])", r"\1", text)
        return json.loads(repaired)
```
- **Lines 177–179:** Cleans residual Gemma 4 reasoning tags even when `enable_thinking=False`.
- **Lines 180–181:** Strips leading ```` ```json ```` and trailing ```` ``` ```` markdown fences.
- **Lines 186–192:** Fast strict `json.loads` first; retries once after removing trailing commas before `}` or `]`.

#### Domain, Enum, Color & Confidence Coercers
```python
# Lines 195–242
def _coerce_domain(raw_val: Any) -> str:
    val = str(raw_val or "ONDC:RET16").strip().upper()
    if val.startswith("RET"):
        val = f"ONDC:{val}"
    valid = {e.value for e in ONDCDomainCode}
    return val if val in valid else ONDCDomainCode.HOME_DECOR.value

def _coerce_enum(raw_val: Any, enum_cls: Any, aliases: Dict[str, str], default: str) -> str:
    val = str(raw_val or default).strip().lower().replace("-", "_").replace(" ", "_")
    val = aliases.get(val, val)
    valid = {e.value for e in enum_cls}
    return val if val in valid else default

def _coerce_color_family(raw_val: Any) -> str:
    val = str(raw_val or "Brown").strip()
    low = val.lower()
    alias_map = {
        "copper": "Orange", "terracotta": "Brown", "rust": "Brown",
        "brass": "Gold", "bronze": "Gold", "golden": "Gold",
        "pewter": "Silver", "steel": "Silver", "metallic": "Silver",
        "ivory": "White", "cream": "Beige", "off_white": "White", "off-white": "White",
        "charcoal": "Black", "gray": "Grey", "multi": "Multicolor", "multicolour": "Multicolor",
    }
    if low in alias_map:
        return alias_map[low]
    return val.title()

def _clamp_conf(raw_val: Any, default: float = 0.9) -> float:
    try:
        v = float(raw_val)
    except (TypeError, ValueError):
        v = default
    return max(0.0, min(1.0, v))
```
- **Lines 195–200:** Handles shorthand `"RET12"` → `"ONDC:RET12"`, but **silently defaults unknown domains to `ONDC:RET16` (`HOME_DECOR`)**.
- **Lines 203–207:** Normalizes kebab/space casing and checks an alias dictionary before validating against `enum_cls`.
- **Lines 210–234:** Maps craft terms (`"terracotta"` → `"Brown"`, `"copper"` → `"Orange"`, `"brass"` → `"Gold"`) onto ONDC filter chip names.
- **Lines 237–242:** Clamps confidence into `[0.0, 1.0]`, defaulting unparseable values to **`0.9`** (optimistic high confidence!).

#### `normalize_wire_payload` & `extract_tool_or_json_payload`
```python
# Lines 245–469 (core structure)
def normalize_wire_payload(raw: Dict[str, Any], product_id: str, views_used: List[str]) -> Dict[str, Any]:
    if "product_identity" in raw and "ondc_taxonomy" in raw:
        out = dict(raw)
        out["product_id"] = product_id
        telemetry = dict(out.get("audit_telemetry") or {})
        if not telemetry.get("views_processed"):
            telemetry["views_processed"] = views_used
        out["audit_telemetry"] = telemetry
        return out

    subcat = str(raw.get("subcat") or raw.get("product") or "Handcrafted Item")
    conf_default = _clamp_conf(raw.get("conf"), 0.9)

    # Materials: accepts list `mats` OR single flat fields `mat`/`mat_fam`/`mat_loc`/`mat_conf`
    ...
    # Secondary colors: caps at [:2], accepts `{name, standard_family}` OR `{c, f}`
    ...
    # Pattern categories: accepts list or single str, maps aliases ("warli" -> "warli_tribal", "plain" -> "solid")
    ...
    # Seals: strips empty strings and literal "none"
    seals = [str(s).strip() for s in (raw.get("seals") or []) if s and str(s).strip().lower() != "none"]
    has_text = bool(raw.get("text", bool(seals or snippets or raw.get("brand"))))

    # Review field: accepts bool, str, or list[str]!
    raw_review = raw.get("review")
    if isinstance(raw_review, bool):
        review_list = ["materials[0].material_name"] if raw_review else []
    elif isinstance(raw_review, str):
        review_list = [raw_review] if raw_review.strip() else []
    elif isinstance(raw_review, list):
        review_list = [str(x) for x in raw_review if x]
    else:
        review_list = []

    # Coerce comp, scale, finish enums and assemble full nested ProductIntelligenceOutput dict
    ...
```
```python
# Lines 442–469
def extract_tool_or_json_payload(response: Dict[str, Any]) -> Dict[str, Any]:
    choices = response.get("choices") or []
    if not choices:
        raise ValueError(f"Model returned empty choices: {response}")
    msg = choices[0].get("message") or {}

    tool_calls = msg.get("tool_calls") or []
    if tool_calls:
        args = (tool_calls[0].get("function") or {}).get("arguments")
        if isinstance(args, dict):
            return args
        if isinstance(args, str) and args.strip():
            return _loads_relaxed_json(_strip_thought_and_fences(args))

    content = msg.get("content") or ""
    cleaned = _strip_thought_and_fences(content)
    if not cleaned:
        raise ValueError("Model returned neither tool_calls arguments nor JSON content.")
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    return _loads_relaxed_json(cleaned)
```
- **Lines 323–331 (`seals` & `has_text`):** Defensively drops `"none"` strings from `seals` so `"seals": ["none"]` never counts as a hallucinated certification mark!
- **Lines 333–341 (`review`):** Notice how forgiving it is—if the LLM outputs `"review": true`, it auto-expands to `["materials[0].material_name"]`.
- **Lines 461–466:** Extracts the outermost `{ ... }` span before passing to `_loads_relaxed_json`.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Compact Gemma 4 Reply With Markdown Fence & Trailing Comma
| Step | Line(s) | Function / Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `457` | `_strip_thought_and_fences(...)` | Strips ```` ```json ```` and ```` ``` ```` | Clean JSON text |
| 2 | `466` → `191` | `_loads_relaxed_json(...)` | Removes `,}` → valid Python `dict` | Trailing comma repaired |
| 3 | `298–384` | `normalize_wire_payload` | `"color_fam": "brass"` → `"Gold"`, `"finish": "hammered"` → `"hammered_mathar"` | Enum/alias coercion |
| 4 | `323` | `seals` filter | `["none"]` → `[]` | Prevents false seal hallucination |

#### Edge / Failure Path — Truncated JSON / Garbage Domain / Bad Confidence
| Step | Line(s) | Function / Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `191` | Truncated reply `{"product":"Diya"` | Raises `JSONDecodeError` | Caught by `predict()` retry loop |
| 2 | `200` | `"domain": "ONDC:RET99"` | Silently returns `"ONDC:RET16"` (`HOME_DECOR`) | No warning logged or review flag added! |
| 3 | `237–242` | `"conf": "high"` (string) | Silently returns `0.9`! | Optimistic default hides invalid confidence |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1` (`ONDCDomainCode`, `CompositionType`, `PhysicalScale`, `SurfaceFinish`, `PatternCategory`), `L3.3`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L3.5` (`System2Engine.predict`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Deterministic Python hydration vs letting LLM output the full verbose schema:* Saves ~180–250 output tokens per request (which is huge on T4 decode speed!) and absorbs harmless synonyms like `"brass"`/`"polished"`.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Optimistic silent defaults mask model failures:** `_clamp_conf("bad")` defaults to `0.9` (line 237), `_coerce_domain("UNKNOWN")` silently returns `HOME_DECOR` (`ONDC:RET16`), and missing `mat` defaults to `"Handcrafted Material"` / `"Metal"`—all *without* flagging `needs_seller_review`!
  2. **Non-`str` crash hazard on `seals` / `raw`:** What if the LLM returns `"seals": "Silk Mark"` (a bare string instead of a list)? Line 323 iterates over characters `['S', 'i', 'l', 'k', ...]`! Compare with `pat` (lines 315–316), which *does* guard `if isinstance(raw_pat, str): raw_pat = [raw_pat]`.
  3. **Inconsistent `dict` check:** `extract_tool_or_json_payload` assumes `args` or parsed JSON is a `dict`; if the LLM emits a JSON *array* `[{...}]`, `_loads_relaxed_json` returns a `list` and `normalize_wire_payload` crashes with `AttributeError`.
  4. **Outermost `{ ... }` trap (lines 461–464):** If Gemma emits two JSON objects or stray braces inside explanatory text, `find("{")` .. `rfind("}")` spans across both and fails `json.loads`.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"What's the danger of silently defaulting invalid enum/confidence values in an LLM post-processor?"*
     **A:** You turn *detectable* errors into *silent data corruption*! If the model outputs `"conf": "uncertain"` and `_clamp_conf` turns it into `0.9`, the product skips human review completely. Safe defaults should be **pessimistic** (`0.0` confidence + append to `needs_seller_review`).
  2. **Q:** *"How do you avoid the `seals: "Silk Mark"` character-iteration bug in Python?"*
     **A:** Always normalize union list inputs with a helper: `if val is None: return []`, `if isinstance(val, str): return [val]`, `if isinstance(val, list): return val`—and raise or log on unexpected types.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Call `normalize_wire_payload({"product": "Saree", "seals": "Silk Mark", "conf": "unsure"}, "test_1", ["front_view"])` and inspect the returned `certification_seals` (`['S', 'i', 'l', 'k', ' ', 'M', 'a', 'r', 'k']`!) and `overall_confidence` (`0.9`!).
- **Rebuild-From-Scratch Target:** Rewrite `_coerce_domain` and `_clamp_conf` to return `(value, was_fallback)` so callers can automatically append any coerced-fallback field to `audit_telemetry.needs_seller_review`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `normalize_wire_payload` check `if "product_identity" in raw and "ondc_taxonomy" in raw:` at line 255?
   <details><summary>Reveal Answer</summary>It provides backward compatibility so both legacy full nested tool-call JSON and new compact flat wire JSON flow smoothly through the exact same validation pipeline.</details>
2. **Code-Trace:** If Gemma 4 outputs `{"seals": "GI Tag"}` (a string instead of a list), what list ends up in `text_and_seals["certification_seals"]`?
   <details><summary>Reveal Answer</summary>`['G', 'I', ' ', 'T', 'a', 'g']` — line 323 iterates over the string character-by-character because there is no `isinstance(..., str)` guard like `pat` has.</details>
3. **Production Failure:** Gemma 4 emits a valid JSON response whose `domain` is `"ONDC:RET99"` (hallucinated) and `conf` is `"low"`. Does it pass Pydantic validation AND skip seller review?
   <details><summary>Reveal Answer</summary>Yes! `_coerce_domain` silently converts `"ONDC:RET99"` to `"ONDC:RET16"` and `_clamp_conf` converts `"low"` to `0.9`, leaving `needs_seller_review` empty.</details>

---
### v3.1 Surgical Code Sync (`system2/engine.py`, Lines 203–213, 250–257, 280–287, 344–372, 504–507)

```python
# Lines 203-213
def _coerce_domain_checked(raw_val: Any) -> Tuple[str, bool]:
    if raw_val is None or not str(raw_val).strip():
        return ONDCDomainCode.HOME_DECOR.value, True
    val = str(raw_val).strip().upper()
    if val.startswith("RET"):
        val = f"ONDC:{val}"
    valid = {e.value for e in ONDCDomainCode}
    if val in valid:
        return val, False
    return ONDCDomainCode.HOME_DECOR.value, True

# Lines 250-257 (pessimistic default 0.0 + NaN guard)
def _clamp_conf(raw_val: Any, default: float = 0.0) -> float:
    try:
        v = float(raw_val)
    except (TypeError, ValueError):
        v = default
    if v != v:  # NaN guard
        v = default
    return max(0.0, min(1.0, v))

# Lines 344-355 (bare-string seals/snippets guard)
    raw_seals = raw.get("seals")
    if isinstance(raw_seals, str):
        raw_seals = [raw_seals]
    elif not isinstance(raw_seals, list):
        raw_seals = []
    seals = [str(s).strip() for s in raw_seals if s and str(s).strip().lower() != "none"]

# Lines 504-507 (verify parsed JSON root is a dict)
    parsed = _loads_relaxed_json(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from model, got {type(parsed).__name__}")
    return parsed
```

#### Updated Branch & Exception Matrix
| Line(s) | Condition / Exception | Trigger Input | Exact Action / Fallback |
|---|---|---|---|
| 205–213 | Unknown/empty domain | `"BAD_DOMAIN"` | Returns `("ONDC:RET16", True)` → flags `ondc_taxonomy.domain_code` in `needs_seller_review` |
| 255–256 | `v != v` (NaN) | `float("nan")` | Clamps pessimistically to `0.0` |
| 345–348 | `isinstance(raw_seals, str)` | `"Silk Mark"` | Wraps as `["Silk Mark"]` instead of iterating characters `['S','i','l','k',…]` |
| 505–506 | Non-dict JSON root | `["list"]` | Raises `ValueError("Expected JSON object from model, got list")` |

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Bare-string `seals` character-splitting bug eliminated.
- **FIXED:** Invalid domains and malformed `conf` no longer silently receive confident `0.9` defaults.
- **MINOR NOTE:** Line 285 (`float(raw["conf"])`) does not flag `raw_conf_bad` when `raw["conf"]` is `NaN`, though `_clamp_conf` still safely clamps it to `0.0`.

