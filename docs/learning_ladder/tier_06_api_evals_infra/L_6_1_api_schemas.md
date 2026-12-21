# Level 6.1 — API Wire Contracts & Schemas (`api/schemas.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.1 — API Wire Contracts & Schemas (api/schemas.py)`
- **Strict Prerequisites:** `L3.1` (`ProductIntelligenceOutput`, `ProductMCQ`), `L4.1` (`VoiceIntelligenceOutput`), `L5.1` (`MultimodalProductRecord`)
- **Exact Source Scope:** `api/schemas.py` (`Lines 1–306` — API request/response contracts across Systems 1–6 + Observability)
- **What You Will Own After This Level:**
  1. Explain why `api/schemas.py` lives at **Tier 6** (importing S2/S3/S4 schemas) rather than Tier 1 in strict topological order.
  2. Map every HTTP request/response model to its exact subsystem (System 1 async jobs, BPP mobile bridge, System 2 async + MCQ + dup search, System 3 voice, System 4 fusion).
  3. Spot validation gaps (e.g., `floor_price <= fair_price <= premium_price` invariant missing, `ArtisanListingPayload` unbounded lists, missing `System1` error codes).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Every mobile app (Amar's Flutter app) needs a **strict menu of order slips and receipts** when talking to our Python server over HTTPS. `api/schemas.py` defines all 28 slips:
- **System 1 Image slips:** upload accepted (`UploadResponse`, HTTP 202), job progress (`JobStatusResponse`), tap coordinate (`TapRefineRequest`), `"Sahi Hai"` approval (`SellerApprovalRequest`).
- **Flutter BPP Bridge slips:** sync studio photo (`SyncProcessResponse`), upload bridge (`BppUploadImageResponse`), publish to ONDC (`ArtisanListingPayload`).
- **System 2, 3, and 4 slips:** thin HTTP envelopes wrapping the domain models we already mastered in Tiers 3, 4, and 5!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **FastAPI Schema-Driven Validation & OpenAPI:** Every `response_model=...` and request body parameter generates interactive Swagger docs (`/docs`), validates incoming JSON automatically (returning HTTP `422 Unprocessable Entity` on bad types/bounds), and strips unexpected fields from responses.
- **Field Bounds (`ge=0.0, le=1.0`, `gt=0`, `min_length=1`):** `TapRefineRequest` blocks out-of-bounds taps (`norm_x=1.5`); `ArtisanListingPayload` rejects zero/negative prices (`gt=0`) and negative stock (`ge=0`).
- **Envelope Composition:** Instead of duplicating 150 lines of System 2/3/4 fields, `System2StatusResponse`, `System3VoiceResponse`, and `System4FuseResponse` embed `ProductIntelligenceOutput`, `VoiceIntelligenceOutput`, and `MultimodalProductRecord` directly!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
Imports `ProductIntelligenceOutput`, `ProductMCQ` (`L3.1`), `VoiceIntelligenceOutput` (`L4.1`), and `MultimodalProductRecord` (`L5.1`). Exports 2 `(str, Enum)` + 26 `BaseModel` classes (no disk I/O, no runtime side effects).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### System 1 & Core Health Schemas
```python
# Lines 15–87
class JobStatus(str, Enum):
    UPLOADED = "UPLOADED"; PROCESSING = "PROCESSING"; VALIDATING = "VALIDATING"
    COMPLETED = "COMPLETED"; ACTION_REQUIRED = "ACTION_REQUIRED"; FAILED = "FAILED"

class UploadResponse(BaseModel):
    job_id: str; product_id: str; status: JobStatus = JobStatus.UPLOADED
    message: str = "..."; estimated_wait_seconds: float = 2.5

class FidelityInfo(BaseModel): delta_e00: float; boundary_f1: float; mask_iou: float; verified: bool
class LatencyInfo(BaseModel): gpu_inference_latency_ms: float; total_processing_latency_ms: float

class JobStatusResponse(BaseModel): ...  # lifecycle, urls, bbox, model_name/version, fidelity, latencies, seller_approval_status
class BatchUploadResponse(BaseModel): ... # batch_id, product_id, total_images, jobs: List[UploadResponse]
class TapRefineRequest(BaseModel):
    norm_x: float = Field(..., ge=0.0, le=1.0)
    norm_y: float = Field(..., ge=0.0, le=1.0)
    is_foreground: bool = True
class SellerApprovalRequest(BaseModel): seller_approved: bool; feedback_note: Optional[str] = None
class SellerApprovalResponse(BaseModel): product_id: str; asset_id: str; status: str; message: str; audit_file_updated: bool
class HealthResponse(BaseModel): status: str; version: str; cuda_available: bool; gpu_count: int; devices: List[str]; storage_root: str
```

#### Flutter BPP Bridge & ONDC Listing Schemas
```python
# Lines 89–155
class BppUploadImageResponse(BaseModel): ... # status="UPLOADED", url, filename, image_type="studio", storage="system1_product_master", optional asset/catalog/urls/quality
class SyncProcessResponse(BaseModel): ...    # status, catalog_id, asset_id, raw/studio/thumb urls, quality_code, bbox, fidelity, latency_ms
class ArtisanListingPayload(BaseModel):
    catalog_id: str; seller_id: str = "default_artisan"
    artisan_name: str = "BazaarSetu Artisan"; cluster_name: str = "Chanderi Handloom Cluster"
    gps_coordinates: str = "24.7118,78.1098"; area_code: str = "473446"
    title_en: str; title_hi: str = ""; description_en: str; description_hi: str = ""
    craft_category: str = "Handloom Silk"; category_id: str = "ONDC:RET12"
    materials: List[str] = Field(default_factory=list); dimensions: str = "1 unit"
    floor_price: float = Field(..., gt=0); fair_price: float = Field(..., gt=0); premium_price: float = Field(..., gt=0)
    raw_image_url: Optional[str] = None; studio_image_url: str = ""
    gallery_images: List[str] = Field(default_factory=list); available_qty: int = Field(default=5, ge=0)
    needs_seller_review: List[str] = Field(default_factory=list)
    certification_seals: List[str] = Field(default_factory=list)
    craft_techniques: List[str] = Field(default_factory=list)
class PublishResponse(BaseModel): ...
class ListingsListResponse(BaseModel): count: int; listings: List[Dict]
```

#### System 2, System 3 & System 4 Envelopes
```python
# Lines 158–252
class System2JobState(str, Enum):
    QUEUED = "queued"; PROCESSING = "processing"; COMPLETED = "completed"; FAILED = "failed"
class DuplicateCandidateInfo(BaseModel): product_id: str; similarity: float; title_en: str = ""; category: str = ""; domain_code: str = ""; thumbnail_url: str = ""
class System2AnalyzeRequest(BaseModel):
    product_id: str = Field(..., min_length=1); views: Optional[Dict[str, str]] = None
    force: bool = False; run_duplicate_check: bool = True; run_escalation: bool = True
    translate_home_decor_for_gateway: bool = False
class System2AnalyzeResponse(BaseModel): product_id: str; status: System2JobState; deduplicated: bool = False; message: str
class System2StatusResponse(BaseModel): ... # wraps result: Optional[ProductIntelligenceOutput], export_domain_code, duplicate_matches, verification_questions, catalog_specs
class System2VerifyQuestionsRequest(BaseModel): answers: Dict[str, Any] = Field(default_factory=dict)
class System2VerifyQuestionsResponse(BaseModel): ...
class VisualDuplicateSearchRequest(BaseModel):
    product_id: Optional[str] = None; image_path: Optional[str] = None
    threshold: float = Field(default=0.88, ge=0.0, le=1.0); top_k: int = Field(default=5, ge=1, le=20)
class VisualDuplicateSearchResponse(BaseModel): ...
class System3VoiceResponse(BaseModel): product_id: str; status: str; quality_code: str; seller_message: str; result: VoiceIntelligenceOutput
class System4FuseResponse(BaseModel): product_id: str; result: MultimodalProductRecord
class System4ResolveRequest(BaseModel): answers: Dict[str, Any] = Field(default_factory=dict)
class System4ResolveResponse(BaseModel): product_id: str; result: MultimodalProductRecord
```
- Notice the casing inconsistency: System 1 `JobStatus` is **UPPERCASE** (`"COMPLETED"`), whereas System 2 `System2JobState` and System 3 `status` are **lowercase** (`"completed"`)!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Validating `TapRefineRequest` & `ArtisanListingPayload`
| Step | Line(s) | Expression | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `65–68` | `TapRefineRequest(norm_x=0.45, norm_y=0.72)` | `is_foreground=True` | Inside `[0, 1]` |
| 2 | `116–140` | `ArtisanListingPayload(catalog_id="c1", title_en="Pot", description_en="Clay", floor_price=100, fair_price=200, premium_price=300)` | Defaults applied | Passes `gt=0` |

#### Failure Path — Invalid Tap & Inverted Pricing
| Step | Line(s) | Expression | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `66` | `TapRefineRequest(norm_x=1.5, norm_y=0.5)` | HTTP `422` (`ValidationError`) | Exceeds `le=1.0` |
| 2 | `129–131` | `floor_price=500, fair_price=200, premium_price=100` | **Passes!** (No cross-field check!) | Missing `@model_validator` |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1`, `L4.1`, `L5.1`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.2`–`L6.6` (`api/server.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Strict Pydantic response models vs returning raw dicts:* Enforces API contract stability for Amar's Flutter client and auto-generates Swagger docs at `/docs`.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **No cross-field price validator on `ArtisanListingPayload` (lines 129–131):** `floor_price > fair_price > premium_price` passes validation!
  2. **Mixed enum casing across systems:** `JobStatus.COMPLETED` (`"COMPLETED"`) vs `System2JobState.COMPLETED` (`"completed"`).
  3. **Unused `ListingsListResponse` (line 153):** `fetch_published_listings` in `server.py` returns plain `dict` instead of `response_model=ListingsListResponse`.
  4. **Hardcoded Chanderi demo defaults** (`cluster_name="Chanderi Handloom Cluster"`, `gps_coordinates="24.7118,78.1098"`, `area_code="473446"`) on `ArtisanListingPayload`—risks fake location data if Flutter omits them!
  5. **`System2AnalyzeRequest.views` & `VisualDuplicateSearchRequest.image_path` accept arbitrary server paths** *(see `L6.5` security audit!)*.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"How would you enforce `floor_price <= fair_price <= premium_price` inside Pydantic v2?"*
     **A:** Add a `@model_validator(mode="after")` method on `ArtisanListingPayload` raising `ValueError` whenever `not (self.floor_price <= self.fair_price <= self.premium_price)`.
  2. **Q:** *"Why should demo GPS coordinates like `"24.7118,78.1098"` never be field defaults on production API schemas?"*
     **A:** Missing client data gets silently replaced with fabricated Chanderi coordinates—corrupting analytics, geo-search, and shipping origin records instead of surfacing a clean `422` or storing `None`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Construct `ArtisanListingPayload` with `floor_price=999, fair_price=100, premium_price=1`—confirm Pydantic accepts it without complaint!
- **Rebuild-From-Scratch Target:** Add `@model_validator(mode="after")` for price monotonicity and replace Chanderi defaults with `Optional[str] = None`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `api/schemas.py` import `system2.schemas`, `system3.schemas`, and `system4.schemas` instead of redefining those models?
   <details><summary>Reveal Answer</summary>Single source of truth—API responses can never drift out of sync with the underlying domain engine schemas.</details>
2. **Code-Trace:** What range does `VisualDuplicateSearchRequest.top_k` allow?
   <details><summary>Reveal Answer</summary>Integers from `1` to `20` inclusive (`default=5`, line 221).</details>
3. **Production Failure:** A frontend developer expects `"COMPLETED"` when polling `/api/v1/system2/status/{pid}` because `/v1/jobs/{jid}` returns `"COMPLETED"`. What happens?
   <details><summary>Reveal Answer</summary>The polling loop never matches—`System2JobState.COMPLETED` is lowercase `"completed"` (line 161), unlike System 1's uppercase `JobStatus.COMPLETED`.</details>

---
### v3.1 Surgical Code Sync (`api/schemas.py`, Lines 32–38, 74–77, 147–159 & 264–303)

```python
# Lines 32-38 (honest optional segmentation metrics)
class FidelityInfo(BaseModel):
    delta_e00: float
    boundary_f1: Optional[float] = None
    mask_iou: Optional[float] = None
    segmentation_evaluated: bool = False
    metric_note: Optional[str] = None
    verified: bool

# Lines 74-77 (exact asset selection in multi-image bundles)
class SellerApprovalRequest(BaseModel):
    seller_approved: bool = Field(..., description="True for 'Sahi Hai', False for rejection")
    asset_id: Optional[str] = Field(default=None, description="Exact asset_id to approve in a multi-image product")
    feedback_note: Optional[str] = None

# Lines 147-159 (price band invariant + honest local status)
    @model_validator(mode="after")
    def _check_price_band(self) -> "ArtisanListingPayload":
        validate_price_band(self.floor_price, self.fair_price, self.premium_price)
        return self

class PublishResponse(BaseModel):
    status: str = "LOCAL_LISTING_SAVED"
    external_marketplace_status: str = "NOT_SUBMITTED"
    ...
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Inverted price bands (`floor > fair`) rejected at request validation (`422`).
- **FIXED:** `PublishResponse` defaults honestly to `LOCAL_LISTING_SAVED` + `NOT_SUBMITTED`.
- **ADDED:** `DraftBuildRequest`, `DraftEditRequest`, `DraftApproveRequest`, `DraftResponse`, `LocalListingSaveResponse`, `PricingCalculateRequest`, `PricingCalculateResponse`, `ObservabilityEventsResponse` (`lines 264–303`).

