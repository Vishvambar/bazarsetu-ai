# Level 4.1 — System 3 Voice Schemas (`system3/schemas.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 4.1 — System 3 Voice Schemas (system3/schemas.py)`
- **Strict Prerequisites:** `L1.1` (Pydantic v2 fundamentals)
- **Exact Source Scope:** `system3/schemas.py` (**Lines 1–69**) — `VoiceStepLabel`, `AudioQualityReport`, `ASRTranscriptSegment`, `NormalizedQuantity`, `VoiceIntelligenceOutput`.
- **What You Will Own After This Level:**
  1. Trace the exact JSON contract persisted to `products/{id}/metadata/system3_voice.json`.
  2. Understand how **per-clip provenance** (`audio_path`, `sha256`, `avg_logprob`, `no_speech_prob`, `quality_report`) feeds downstream audio QA and System 4 fusion.
  3. Spot why `status: str` and `quality_code: str` are loosely typed vs closed Enums.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
When an artisan speaks into their phone in Marathi, Hindi, or Hinglish—either one long note OR step-by-step clips (`name`, `material`, `pricing`, `dimensions`)—System 3 needs a **structured voice receipt** so downstream fusion (System 4) doesn't re-parse raw messy transcripts. `system3/schemas.py` defines that receipt: quality check result, word-for-word transcript + SHA-256 link back to the original audio clip, normalized weight/price/days, and any still-missing fields.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`(str, Enum)`:** `VoiceStepLabel` enables JSON-native labels (`"name"`, `"material"`, `"pricing"`, `"dimensions"`, `"full_description"`).
- **Nested Pydantic Composition:** `VoiceIntelligenceOutput` embeds `List[ASRTranscriptSegment]`, each embedding an `AudioQualityReport`, giving full audit traceability down to every individual uploaded voice clip.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
Pure schema module (**zero internal imports**). Key models:
- `VoiceStepLabel`: `NAME`, `MATERIAL`, `PRICING`, `DIMENSIONS`, `FULL_DESCRIPTION`.
- `AudioQualityReport`: `passed: bool`, `quality_code: str`, `seller_message: str`, `quality_gate_mode: str`, `file_size_bytes: int`, optional `duration_seconds`, `rms_dbfs`, `peak_dbfs`.
- `ASRTranscriptSegment`: `step_label`, `audio_path`, `sha256`, `text`, `language`, `duration`, `avg_logprob`, `no_speech_prob`, `quality_report`.
- `NormalizedQuantity`: `value: float`, `unit: str`, `raw_text: str`, `normalized_grams: Optional[float]`.
- `VoiceIntelligenceOutput`: top-level record (`status`, `quality_code`, `seller_message`, `quality_gate_mode`, `extractor_used`, `detected_language`, `transcript`, `clips`, `product_name`, `materials`, `colors`, `dimensions`, `weight_or_quantity`, `production_time_days`, `seller_cost_inr`, `missing_fields`).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

```python
# Lines 13–69
class VoiceStepLabel(str, Enum):
    NAME = "name"
    MATERIAL = "material"
    PRICING = "pricing"
    DIMENSIONS = "dimensions"
    FULL_DESCRIPTION = "full_description"

class AudioQualityReport(BaseModel):
    passed: bool
    quality_code: str
    seller_message: str
    quality_gate_mode: str
    file_size_bytes: int
    duration_seconds: Optional[float] = None
    rms_dbfs: Optional[float] = None
    peak_dbfs: Optional[float] = None

class ASRTranscriptSegment(BaseModel):
    step_label: Optional[str] = None
    audio_path: str
    sha256: str
    text: str = ""
    language: Optional[str] = None
    duration: Optional[float] = None
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    quality_report: AudioQualityReport

class NormalizedQuantity(BaseModel):
    value: float
    unit: str
    raw_text: str
    normalized_grams: Optional[float] = None

class VoiceIntelligenceOutput(BaseModel):
    product_id: str
    status: str  # "completed" | "quality_rejected"
    quality_code: str
    seller_message: str
    quality_gate_mode: str
    extractor_used: str
    detected_language: Optional[str] = None
    transcript: str = ""
    clips: List[ASRTranscriptSegment] = Field(default_factory=list)
    product_name: Optional[str] = None
    materials: List[str] = Field(default_factory=list)
    colors: List[str] = Field(default_factory=list)
    dimensions: Optional[str] = None
    weight_or_quantity: Optional[NormalizedQuantity] = None
    production_time_days: Optional[float] = None
    seller_cost_inr: Optional[float] = None
    missing_fields: List[str] = Field(default_factory=list)
```
- **Lines 21–30:** `rms_dbfs` / `peak_dbfs` are `Optional` because compressed formats (`.m4a`/`.ogg`/`.mp3`) bypass PCM sample decoding when `ffprobe` or `groq_post_asr` mode runs!
- **Lines 44–49:** Preserves *both* raw phrase (`raw_text="adha kilo"`) and canonical metric (`normalized_grams=500.0`) so System 4 can display human-readable quotes while doing exact arithmetic conflict checks!
- **Line 53:** Comment documents `"completed" | "quality_rejected"`, enforced by convention rather than `Literal`.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Single Hinglish Clip
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `44–49` | `NormalizedQuantity(value=500, unit="g", raw_text="adha kilo", normalized_grams=500.0)` | Valid model | Dual raw + metric tracking |
| 2 | `51–69` | `VoiceIntelligenceOutput(..., status="completed", seller_cost_inr=250.0)` | Valid JSON record | Ready for System 4 |

#### Failure Path — Missing Required `quality_report`
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `41` | `ASRTranscriptSegment(audio_path="a.wav", sha256="x")` | `ValidationError` | `quality_report` has no default |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1` (zero internal imports).
- **Who Uses This Brick Next (Forward Pointer Only):** `L4.2`–`L4.8` (all System 3 modules), `L5.2`–`L5.4` (System 4), `L6.1` (`api/schemas.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Separate `NormalizedQuantity` storing both `raw_text` and `normalized_grams` vs storing only `"500 g"` string:* Enables exact numeric percentage comparison (`> 15%` weight mismatch) in System 4 without re-running regexes.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`status` (line 53) and `step_label` (line 33) are plain `str` instead of `Literal` / `VoiceStepLabel`:** Typos like `"complete"` or `"cost"` bypass validation.
  2. **No `ge=0` constraint on `seller_cost_inr`, `production_time_days`, or `value`:** Negative prices or weights pass Pydantic validation silently.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why store `sha256` and `avg_logprob` / `no_speech_prob` inside every `ASRTranscriptSegment`?"*
     **A:** Full auditability and failure triage: if extraction produces bad attributes, you can trace back to the exact immutable audio bytes AND immediately tell whether the root cause was poor ASR audio (`no_speech_prob` high) or an extraction bug.
  2. **Q:** *"Why keep `raw_text` alongside `normalized_grams` in `NormalizedQuantity`?"*
     **A:** Sellers trust quotes matching their own words (`"adha kilo"`) in clarification prompts, while backend conflict detection needs canonical numbers (`500.0` grams) to compare reliably against OCR label text (`"1 kg"`).

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Instantiate `VoiceIntelligenceOutput(product_id="p1", status="banana", quality_code="OK", seller_message="", quality_gate_mode="wav_pcm", extractor_used="rule_based", seller_cost_inr=-500)`—observe Pydantic accepts both `"banana"` and `-500`!
- **Rebuild-From-Scratch Target:** Tighten `status` to `Literal["completed", "quality_rejected"]` and add `Field(ge=0)` on numeric quantities/prices.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why are `rms_dbfs` and `peak_dbfs` optional on `AudioQualityReport`?
   <details><summary>Reveal Answer</summary>Compressed audio formats (`.m4a`/`.ogg`/`.mp3`) cannot be decoded directly by Python's stdlib `wave` module; when `ffprobe` or `groq_post_asr` runs, sample-level dBFS is unavailable.</details>
2. **Code-Trace:** Can `VoiceIntelligenceOutput` be created with `clips=[]`?
   <details><summary>Reveal Answer</summary>Yes—line 59 uses `default_factory=list` with no `min_length=1` (needed when an empty upload triggers `AUDIO_EMPTY`).</details>
3. **Production Failure:** A downstream caller compares `out.status == "COMPLETED"` (uppercase) instead of `"completed"`. Does anything warn them?
   <details><summary>Reveal Answer</summary>No—`status` is a plain `str` (line 53), so casing bugs fail silently.</details>

