# Level 3.1 — System 2 Locked Contract & Schemas (`system2/schemas.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.1 — System 2 Locked Contract & Schemas (system2/schemas.py)`
- **Strict Prerequisites:** `L1.1` (Pydantic v2 fundamentals)
- **Exact Source Scope:** `system2/schemas.py` (**Lines 1–220**) — 5 enums (`ONDCDomainCode`, `CompositionType`, `PhysicalScale`, `SurfaceFinish`, `PatternCategory`), 12 nested Pydantic v2 models (`ColorSwatch` … `ProductIntelligenceOutput`), plus 2 MCQ models (`QuestionOption`, `ProductMCQ`).
- **What You Will Own After This Level:**
  1. Explain how one locked Pydantic v2 contract synchronizes GPU 1 Gemma 4 decoding, FastAPI responses, ONDC gateway export (`RET16 → RET15`), and the 43-product golden eval harness.
  2. Understand `class MyEnum(str, Enum)` for JSON-safe string enums and `Field(ge=..., le=..., min_length=..., max_length=...)` constraints.
  3. Spot real schema design trade-offs (free-form `str` for `standard_family` / `material_family` vs strict enums, unused `Optional`/`Any` nuance, `needs_seller_review` dot-path convention).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Before asking a 12-billion-parameter vision model (`Gemma 4`) to inspect a photo of a hammered copper kalash, you need a **strict printed catalog form** so the model can't invent weird keys like `"metal_type"` one day and `"primary_material"` the next.

`system2/schemas.py` is that **locked catalog form**—covering identity, ONDC domain (`RET10`/`RET12`/`RET16`), colors, materials, craft techniques, structural parts, certification seals (`Silk Mark`, `Handloom Mark`, `GI Tag`, `FSSAI`), seller review flags, and follow-up multiple-choice questions (`ProductMCQ`).

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`class Foo(str, Enum)`:** Inherits from *both* `str` and `Enum`, meaning `ONDCDomainCode.FASHION == "ONDC:RET12"` is `True` and `json.dumps` / Pydantic serialize it cleanly as a string rather than an enum wrapper.
- **Pydantic v2 Constraints (`Field(...)`):**
  - `...` (Ellipsis) = **required field** (no default).
  - `ge=0.0, le=1.0` = closed confidence interval $[0, 1]$.
  - `min_length=1`, `max_length=2` = list cardinality guardrails (prevents empty `materials` or bloated keyword lists).
  - `Literal["verify_prediction", "complete_catalog"]` = closed inline string union without needing a standalone Enum class.
- **`default_factory=list`:** Same rule as dataclasses—avoids sharing a single mutable list across instances.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
Pure schema module (**zero internal imports**). Key top-level outputs:
- **`ProductIntelligenceOutput`** (10 sections): `product_id`, `product_identity`, `ondc_taxonomy`, `color_profile`, `materials` (`min_length=1`), `pattern_and_craft`, `structural_components`, `text_and_seals`, `marketplace_enrichment`, `audit_telemetry`.
- **`ProductMCQ`**: `question_id`, `target_field`, `purpose` (`verify_prediction | complete_catalog`), `question_text`, `options` (2–6 `QuestionOption`), `allow_multiple`, `allow_custom_input`, `default_option_id`, `required`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Domain & Classification Enums
```python
# Lines 18–73
class ONDCDomainCode(str, Enum):
    GROCERY = "ONDC:RET10"
    FNB = "ONDC:RET11"
    FASHION = "ONDC:RET12"
    BPC = "ONDC:RET13"
    ELECTRONICS = "ONDC:RET14"
    APPLIANCES = "ONDC:RET15"
    HOME_DECOR = "ONDC:RET16"  # Internal code for Crafts, Pottery & Metalware (exportable as RET15)
    AGRICULTURE = "ONDC:RET17"
    HEALTH_WELLNESS = "ONDC:RET18"

    def to_gateway_domain(self, translate_home_decor: bool = False) -> str:
        if translate_home_decor and self == ONDCDomainCode.HOME_DECOR:
            return "ONDC:RET15"
        return self.value

class CompositionType(str, Enum):
    SINGLE_ITEM = "single_item"
    MATCHED_SET = "matched_set"
    MULTIPACK = "multipack"
    PRODUCT_WITH_PACKAGING = "product_with_packaging"

class PhysicalScale(str, Enum):
    POCKET_WEARABLE = "pocket_wearable"
    HANDHELD = "handheld"
    TABLETOP = "tabletop"
    FLOOR_STANDING = "floor_standing"
    DRAPED_FABRIC = "draped_fabric"

class SurfaceFinish(str, Enum):
    MATTE = "matte"
    GLOSSY = "glossy"
    METALLIC = "metallic"
    OXIDIZED_ANTIQUE = "oxidized_antique"
    RAW_NATURAL = "raw_natural"
    WOVEN_TEXTILE = "woven_textile"
    HAMMERED_MATHAR = "hammered_mathar"  # Pune Tambat Ali copper/brass technique
    GLAZED = "glazed"

class PatternCategory(str, Enum):
    SOLID = "solid"
    GEOMETRIC = "geometric"
    FLORAL = "floral"
    TRADITIONAL_MOTIF = "traditional_motif"
    WARLI_TRIBAL = "warli_tribal"
    STRIPED = "striped"
    CHECKED = "checked"
    ABSTRACT = "abstract"
```
- **Lines 26 & 31–34:** Crucial Indian commerce nuance! BazarSetu internally tags crafts/metalware/pottery as `ONDC:RET16`, while official Beckn v1.2.5 gateway exports can translate `HOME_DECOR` → `"ONDC:RET15"` via `to_gateway_domain(translate_home_decor=True)`.
- **Lines 60 & 69:** Domain-specific enums directly encode Indian craft vocabulary (`hammered_mathar` from Pune's Tambat Ali, `warli_tribal` from Maharashtra).

#### Visual, Material, Craft, Structural & Seal Models
```python
# Lines 75–144 (key constraints)
class ColorSwatch(BaseModel):
    name: str = Field(...)
    standard_family: str = Field(...)

class ColorProfile(BaseModel):
    primary_color: ColorSwatch
    secondary_colors: List[ColorSwatch] = Field(default_factory=list, max_length=2)
    surface_finish: SurfaceFinish
    color_distribution: str = Field(...)

class MaterialDetail(BaseModel):
    material_name: str = Field(...)
    material_family: str = Field(...)
    location: str = Field(default="main_body", ...)
    confidence: float = Field(..., ge=0.0, le=1.0)

class PatternAndCraft(BaseModel):
    has_pattern: bool
    pattern_categories: List[PatternCategory] = Field(default_factory=list)
    craft_techniques: List[str] = Field(default_factory=list, ...)
    motif_description: Optional[str] = Field(None, ...)

class StructuralComponent(BaseModel):
    component_type: str = Field(...)
    detail: str = Field(...)

class TextAndSeals(BaseModel):
    has_visible_text: bool
    brand_or_artisan_mark: Optional[str] = None
    certification_seals: List[str] = Field(default_factory=list, ...)
    visible_text_snippets: List[str] = Field(default_factory=list, max_length=3)
    text_legibility_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    needs_highres_label_crop: bool = Field(default=False, ...)
```
- Notice `TextAndSeals.needs_highres_label_crop` and `text_legibility_confidence`: these two fields act as the **routing trigger** for Step 6 high-res label escalation (`L3.6`).
- `max_length=2` on `secondary_colors` and `max_length=3` on `visible_text_snippets` deliberately cap output token bloat on Gemma 4.

#### Taxonomy, Identity, Enrichment, Audit, Root & MCQ Models
```python
# Lines 146–220 (key fields)
class ONDCTaxonomy(BaseModel):
    domain_code: ONDCDomainCode
    category: str
    subcategory: str
    generic_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)

class ProductIdentity(BaseModel):
    apparent_product: str
    catalog_title_en: str
    description_en: str
    composition_type: CompositionType = CompositionType.SINGLE_ITEM
    set_contents: List[str] = Field(default_factory=list)
    physical_scale: PhysicalScale

class MarketplaceEnrichment(BaseModel):
    target_audience: str = Field(default="home_utility", ...)
    occasions: List[str] = Field(default_factory=list, max_length=3)
    search_keywords: List[str] = Field(default_factory=list, max_length=6)

class AuditTelemetry(BaseModel):
    views_processed: List[str] = Field(...)
    overall_confidence: float = Field(..., ge=0.0, le=1.0)
    needs_seller_review: List[str] = Field(default_factory=list, ...)

class ProductIntelligenceOutput(BaseModel):
    product_id: str
    product_identity: ProductIdentity
    ondc_taxonomy: ONDCTaxonomy
    color_profile: ColorProfile
    materials: List[MaterialDetail] = Field(..., min_length=1)
    ...

class QuestionOption(BaseModel):
    option_id: str
    label: str
    value: Any
    is_model_prediction: bool = False

class ProductMCQ(BaseModel):
    question_id: str
    target_field: str
    purpose: Literal["verify_prediction", "complete_catalog"]
    question_text: str
    options: List[QuestionOption] = Field(..., min_length=2, max_length=6)
    allow_multiple: bool = False
    allow_custom_input: bool = True
    default_option_id: Optional[str] = None
    required: bool = True
```
- **Lines 160–169:** `ProductIdentity` is strictly **English-only** (`catalog_title_en`, `description_en`), keeping token count low and fast on T4 GPUs (per git commit `3feaae9`).
- **Lines 180–188:** `AuditTelemetry.needs_seller_review` uses dot-path strings like `["materials[0].material_name"]` or `["ondc_taxonomy.category"]` so the UI and MCQ generator know *which* exact field requires human verification.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Validating a Hammered Copper Kalash
| Step | Line(s) | Expression | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `191` | `ProductIntelligenceOutput.model_validate(d)` | Validated Pydantic object | All required fields & bounds pass |
| 2 | `31–34` | `out.ondc_taxonomy.domain_code.to_gateway_domain(True)` | `"ONDC:RET15"` | Translates internal `RET16` for Beckn gateway |
| 3 | `211` | `ProductMCQ(..., options=[opt1, opt2])` | Valid MCQ | `2 <= len(options) <= 6` |

#### Failure Path — Invalid Confidence or Too Many Secondary Colors
| Step | Line(s) | Expression | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `109` | `MaterialDetail(..., confidence=1.2)` | `ValidationError` | Exceeds `le=1.0` |
| 2 | `196` | `materials=[]` | `ValidationError` | Violates `min_length=1` |
| 3 | `88` | `secondary_colors` has 3 swatches | `ValidationError` | Exceeds `max_length=2` |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1` (Pydantic v2 — zero internal imports).
- **Who Uses This Brick Next (Forward Pointer Only):** `L3.3`–`L3.11` (all System 2 modules), `L5.1`–`L5.4` (System 4), `L6.1` (`api/schemas.py`), `L6.10` (`eval/system2_eval.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Pydantic v2 vs raw TypedDict / JSON Schema files:* Single source of truth! Generates OpenAPI docs, JSON Schema (`model_json_schema()`) for LLM tool-calling, *and* runtime validation in one place.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`standard_family`, `material_family`, and `certification_seals` are plain `str` instead of `Enum`/`Literal`:** So `"Golden"` or `"terracotta"` slips past Pydantic validation unless caught by normalizer/eval lowercase checks.
  2. **`ONDC:RET16` vs `RET15` ambiguity:** Naming `APPLIANCES = "ONDC:RET15"` and `HOME_DECOR = "ONDC:RET16"` collides when `to_gateway_domain(True)` exports `HOME_DECOR` as `"ONDC:RET15"`.
  3. **No custom validator on `needs_seller_review` dot-paths** or `catalog_title_en` length bounds (docstring says 40–70 chars, schema enforces no `min_length`/`max_length`).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why keep `secondary_colors` capped at `max_length=2` and `visible_text_snippets` at `max_length=3` directly inside the Pydantic schema?"*
     **A:** Two reasons: (1) stops runaway repetitive LLM outputs from blowing `max_tokens` and latency budgets, and (2) ensures downstream mobile UI chips stay scannable on small phone screens.
  2. **Q:** *"How does `class ONDCDomainCode(str, Enum)` behave differently from `class ONDCDomainCode(Enum)` in Python JSON APIs?"*
     **A:** Subclassing `str` makes enum members directly comparable to raw strings (`== "ONDC:RET12"`) and natively JSON-serializable without custom encoders.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Call `ProductIntelligenceOutput.model_json_schema()` and count how many `$defs` entries and lines it produces—you'll immediately see *why* Level 3.3 needed a `$ref/$defs` inliner and why full schema tool-calling slowed down T4 inference!
- **Rebuild-From-Scratch Target:** Convert `ColorSwatch.standard_family` and `MaterialDetail.material_family` into strict `(str, Enum)` types and check what existing tests fail or catch!

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `ProductIntelligenceOutput` expose `to_gateway_domain(translate_home_decor=True)` on `ONDCDomainCode`?
   <details><summary>Reveal Answer</summary>BazarSetu uses `ONDC:RET16` internally for crafts/pottery/metalware (aligned with the Flutter client & legacy BPP mapper), whereas Beckn v1.2.5 gateway exports map those items under `ONDC:RET15`.</details>
2. **Code-Trace:** Does `MaterialDetail(material_name="Brass", material_family="InvalidFamily", confidence=0.9)` raise a `ValidationError`?
   <details><summary>Reveal Answer</summary>No! `material_family` is typed as plain `str` (line 99), not an Enum or Literal.</details>
3. **Production Failure:** A model returns `materials: []` for an ambiguous dark image. What happens during validation?
   <details><summary>Reveal Answer</summary>Pydantic raises `ValidationError` because `materials` enforces `min_length=1` (line 196), triggering `System2Engine`'s retry loop.</details>

