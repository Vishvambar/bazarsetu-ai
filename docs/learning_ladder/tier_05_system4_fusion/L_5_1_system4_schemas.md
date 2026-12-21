# Level 5.1 — System 4 Multimodal Fusion Schemas (`system4/schemas.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 5.1 — System 4 Multimodal Fusion Schemas (system4/schemas.py)`
- **Strict Prerequisites:** `L3.1` (`ProductMCQ`)
- **Exact Source Scope:** `system4/schemas.py` (**Lines 1–76**) — `ProvenanceSource`, `FusionMode`, `ContradictionCheckStatus`, `FusedField`, `ContradictionRecord`, `ResolutionAuditEntry`, `MultimodalProductRecord`.
- **What You Will Own After This Level:**
  1. Explain **field-level provenance tracking** (`seller_voice` vs `visual_observation` vs `image_ocr` vs `deterministic_normalized` vs `human_confirmed`).
  2. Understand why **partial-run status flags** (`fusion_mode` + `contradiction_check_status`) prevent silent false negatives when only Vision *or* only Voice has finished so far.
  3. Trace the immutable audit trail structure (`ResolutionAuditEntry`) logged when sellers resolve contradictions.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
When System 2 ("the eyes") and System 3 ("the ears") both inspect a product, they sometimes disagree—maybe the jar label says `"500g"` while the artisan said `"1 kg"`, or the photo looks `"Brass"` while the voice note says `"Copper"`.

`system4/schemas.py` is the **unified courtroom dossier** combining both witnesses *without ever erasing what either witness originally said*:
- Every field stores **who said it** (`provenance`), **how sure** (`confidence`), plus `vision_value` and `voice_value` side by side.
- Any clash becomes a `ContradictionRecord` with severity and explanation.
- Every seller fix adds a permanent timestamped line to `resolution_audit_log`.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Provenance Metadata Pattern:** Instead of storing `"primary_color": "Gold"`, storing `FusedField(value="Gold", provenance="visual_observation", confidence=0.92, vision_value="Gold", voice_value="Copper")` lets UIs render trust badges, preserves conflict history, and powers idempotent re-fusion!
- **Distinguishing "Checked & Clean" vs "Skipped":** `contradiction_check_status` separates `executed` (both eyes & ears agreed!) from `skipped_partial_input` (only one modality existed, so zero conflicts does *not* mean verified!).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
Imports `ProductMCQ` from `system2.schemas` (`L3.1`). Defines 3 `(str, Enum)` types and 4 Pydantic v2 models persisted to `storage/products/{id}/metadata/system4_multimodal.json`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

```python
# Lines 15–76
class ProvenanceSource(str, Enum):
    SELLER_VOICE = "seller_voice"
    VISUAL_OBSERVATION = "visual_observation"
    IMAGE_OCR = "image_ocr"
    DETERMINISTIC_NORMALIZED = "deterministic_normalized"
    HUMAN_CONFIRMED = "human_confirmed"

class FusionMode(str, Enum):
    FULL_MULTIMODAL = "full_multimodal"
    VISION_ONLY = "vision_only"
    VOICE_ONLY = "voice_only"

class ContradictionCheckStatus(str, Enum):
    EXECUTED = "executed"
    SKIPPED_PARTIAL_INPUT = "skipped_partial_input"

class FusedField(BaseModel):
    value: Any
    provenance: ProvenanceSource
    confidence: float = Field(..., ge=0.0, le=1.0)
    vision_value: Optional[Any] = None
    voice_value: Optional[Any] = None

class ContradictionRecord(BaseModel):
    conflict_id: str
    field_name: str
    conflict_type: Literal["color_family", "material_family", "quantity_weight", "category_identity"]
    vision_value: Any
    voice_value: Any
    severity: Literal["high", "medium"] = "high"
    reason: str
    resolved: bool = False

class ResolutionAuditEntry(BaseModel):
    field: str
    previous_vision_value: Optional[Any] = None
    previous_voice_value: Optional[Any] = None
    confirmed_value: Any
    resolved_at_iso: str

class MultimodalProductRecord(BaseModel):
    product_id: str
    fusion_mode: FusionMode
    contradiction_check_status: ContradictionCheckStatus
    fields: Dict[str, FusedField] = Field(default_factory=dict)
    contradictions: List[ContradictionRecord] = Field(default_factory=list)
    clarification_questions: List[ProductMCQ] = Field(default_factory=list)
    needs_seller_review: List[str] = Field(default_factory=list)
    resolution_audit_log: List[ResolutionAuditEntry] = Field(default_factory=list)
    updated_at_iso: str
```
- **Lines 42–55:** Notice `conflict_type` is strictly locked to the 4 deterministic conflict checks (`Literal[...]`)—unlike looser string fields in earlier tiers!
- **Lines 58–63:** `ResolutionAuditEntry` captures before/after values + UTC ISO timestamp for compliance and ML error-analysis ("how often do sellers overrule vision on color vs material?").

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Full Multimodal Conflict Record
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `34–39` | `FusedField(value="Brass", provenance="visual_observation", confidence=0.9, vision_value="Brass", voice_value="Copper")` | Valid field | Both raw claims preserved |
| 2 | `42–55` | `ContradictionRecord(..., conflict_type="material_family", severity="high")` | Valid conflict | Passes `Literal` check |

#### Failure Path — Unknown Conflict Type
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `45` | `conflict_type="price_mismatch"` | `ValidationError` | Closed `Literal` union rejects typo/unimplemented type |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1` (`ProductMCQ`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L5.2`–`L5.5` (all System 4 modules), `L6.1` (`api/schemas.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Single `system4_multimodal.json` reusing System 2's `ProductMCQ` vs inventing a new conflict schema:* Reusing `ProductMCQ` means Amar's Flutter app uses **one single MCQ UI component** for both System 2 verification and System 4 conflict resolution!
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`FusedField.value` is typed `Any`:** Clean for heterogeneous fields (`str`, `float`, `list`, `dict`), yet gives no schema check per field key (`fields["seller_cost_inr"]` could hold a string!).
  2. **No `actor_id` / `seller_id` in `ResolutionAuditEntry`:** Records *what* changed and *when*, not *who* confirmed it.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is `ContradictionCheckStatus.SKIPPED_PARTIAL_INPUT` essential in an asynchronous multimodal system?"*
     **A:** If Vision completes first and Voice hasn't arrived yet, `contradictions == []` means "we couldn't cross-check yet", NOT "Vision and Voice agreed". Downstream publishing gates must tell those two states apart.
  2. **Q:** *"What business analytics can you mine from `ResolutionAuditEntry` in production?"*
     **A:** Per-field override rates (`vision_value != confirmed_value` vs `voice_value != confirmed_value`) pinpoint systematic model weaknesses—e.g., if sellers constantly override `color_family` on warm lighting shots, you immediately know where to fix Stage F AWB or collect fine-tuning data.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Try building `ContradictionRecord(conflict_id="x", field_name="f", conflict_type="unknown", vision_value=1, voice_value=2, reason="r")` and confirm Pydantic rejects it.
- **Rebuild-From-Scratch Target:** Add optional `resolved_by: str` and a `schema_version: str = "1.0"` field on `MultimodalProductRecord` for forward-compatible JSON migrations.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `MultimodalProductRecord` reuse `ProductMCQ` from `system2/schemas.py`?
   <details><summary>Reveal Answer</summary>It creates one unified frontend UI contract—the mobile app can render both System 2 verification cards and System 4 conflict-resolution cards identically.</details>
2. **Code-Trace:** Can `FusedField` have `vision_value=None` and `voice_value="Red"`?
   <details><summary>Reveal Answer</summary>Yes—both fields default to `None` (lines 38–39), supporting `VOICE_ONLY` and `VISION_ONLY` partial modes.</details>
3. **Production Failure:** A dashboard counts `len(record.contradictions) == 0` as "verified consistent". What breaks?
   <details><summary>Reveal Answer</summary>Every `VISION_ONLY` and `VOICE_ONLY` record also has zero contradictions because `contradiction_check_status == "skipped_partial_input"`—falsely inflating the verified-consistent rate!</details>

