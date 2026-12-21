# Level 6.0b — System 5: Catalogue Draft Builder & Local Approval Gate (`system5/catalogue_builder.py`)

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.0b — System 5: Editable Versioned Drafts & Local Listing Gate`
- **Strict Prerequisites:** `L1.2`, `L1.4`, `L5.1`, `L6.0a`
- **Exact Source Scope:** `system5/catalogue_builder.py` (Lines 1–320) — `REQUIRED_DRAFT_FIELDS`, `PublishGateError`, `CatalogueDraft`, `LocalListingRecord`, `CatalogueDraftBuilder`, `persist_draft_json`
- **What You Will Own After This Level:**
  - Trace how a System 4 multimodal record turns into an editable, versioned, provenance-preserving `CatalogueDraft`.
  - Explain the 3 hard gates enforced before `LOCAL_LISTING_SAVED` (required fields, zero unresolved high-severity conflicts, exact `draft_version` approval).
  - Explain why editing **any** field automatically invalidates prior approval.

### Section 2: Plain-English Mental Model (Zero Jargon First)
Think of a draft like a **notarized contract**. You can redline the price or material as many times as you like (`draft_version` increments `1 -> 2 -> 3`), and every edit **voids the previous signature** (`seller_approved_version = None`). Only when all blank required lines are filled, zero major disagreements remain between photo and voice, the price isn't below cost floor, and the seller explicitly signs the **exact current version** can it be filed locally as `LOCAL_LISTING_SAVED` (with `external_marketplace_status = "NOT_SUBMITTED"` — never falsely stamped "ONDC Live").

*What breaks without it:* Conflicting or unverified AI guesses leak straight into saved listings, or a seller approves v1 and a later silent edit ships v2 unapproved.

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Optimistic Version Locking (`expected_version`):** Prevents approving stale state if a draft changed between when the seller viewed it and when they tapped "Approve".
- **Content Hash (`SHA-256` truncated to 16 hex chars):** Fingerprints the meaningful fields (excluding timestamps/approval metadata) to detect real content changes.
- **Pydantic Immutable Copy (`model_copy(update={...})`):** Returns a fresh updated model without mutating the old reference in place.
- **Atomic Persistence (`tmp.replace(target)`):** Prevents half-written JSON drafts on crash.

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Input:** `MultimodalProductRecord` (`L5.1`), `seller_id`, optional `studio_image_url`, optional `CostBreakdownInput` (`L6.0a`), optional `final_price_inr`, optional `existing_draft`.
- **Outputs:**
  - `CatalogueDraft` (`status`: `"DRAFT" | "APPROVED_LOCAL" | "LOCAL_LISTING_SAVED"`, `draft_version`, `field_provenance`, `unresolved_conflicts`, `missing_required_fields`, `seller_approved_version`, `content_hash`).
  - `LocalListingRecord` (`status="LOCAL_LISTING_SAVED"`, `external_marketplace_status="NOT_SUBMITTED"`).
- **Error:** `PublishGateError(blockers: List[str])`.

### Section 5: Exhaustive Block-by-Block Code Walkthrough
- **Lines 32–96:** Defines `REQUIRED_DRAFT_FIELDS` (`product_name`, `category`, `domain_code`, `description_en`, `final_price_inr`), `PublishGateError` storing structured `blockers`, `CatalogueDraft`, and `LocalListingRecord`.
- **Lines 99–118 (`_compute_missing_required`, `_compute_draft_hash`, `_refresh_draft`):** Recomputes missing required fields and content hash after every build/edit so derived flags are never stale.
- **Lines 124–192 (`build_from_multimodal`):** Copies System 4 field values + provenance map (`field_provenance`). Resolves `final_price_inr` in priority order: explicit seller price → `pricing.recommended_price` → positive `seller_cost_inr`. Collects unresolved conflicts (`not c.resolved`), bumps `draft_version` if updating an existing draft, and resets approval to `None`.
- **Lines 195–231 (`apply_seller_edits`):** Enforces a strict 11-field `allowed` allowlist, marks edited fields as `ProvenanceSource.HUMAN_CONFIRMED`, optionally recalculates `pricing`, bumps `draft_version`, sets `status = "DRAFT"`, and clears `seller_approved_version` / `seller_approved_at_iso`.
- **Lines 233–249 (`get_save_blockers`):** Checks 3 independent blockers: (1) missing required fields, (2) unresolved `severity == "high"` contradictions, (3) `final_price_inr < minimum_sustainable_price`.
- **Lines 251–267 (`approve_draft`):** Rejects stale `expected_version != draft.draft_version` and any active blocker before stamping `APPROVED_LOCAL` + `seller_approved_version`.
- **Lines 269–309 (`finalize_local_listing`):** Re-checks all blockers AND verifies `seller_approved_version == draft.draft_version` before returning `LocalListingRecord` with `status="LOCAL_LISTING_SAVED"` and `external_marketplace_status="NOT_SUBMITTED"`.
- **Lines 312–320 (`persist_draft_json`):** Uses `resolve_within_base` (path traversal guard) + temp-file `replace()` inside `products/<id>/metadata/catalogue_draft.json`.

### Section 6: Step-by-Step Concrete Dry-Run Trace Table
| Step | Line(s) | Call | Exact State / Result | Why |
|---|---|---|---|---|
| 1 | 124–192 | `build_from_multimodal(s4_with_silk_vs_cotton, cost_input=...)` | `draft_version=1`, `unresolved_conflicts=[conflict_material_family]`, `final_price_inr=2000.0` | Auto-built from S4 + S6 |
| 2 | 251–258 | `approve_draft(draft, expected_version=1)` | Raises `PublishGateError(["Unresolved blocking conflict(s): conflict_material_family"])` | High-severity conflict blocks approval |
| 3 | 124–192 | Rebuild after S4 resolves `materials="Silk"` | `draft_version=2`, `unresolved_conflicts=[]` | Clean draft |
| 4 | 251–267 | `approve_draft(draft_v2, expected_version=2)` | `status="APPROVED_LOCAL"`, `seller_approved_version=2` | Exact version approved |
| 5 | 269–309 | `finalize_local_listing(draft_v2)` | `LocalListingRecord(status="LOCAL_LISTING_SAVED", external_marketplace_status="NOT_SUBMITTED")` | Honest local save |
| 6 (Edge) | 195–231 | `apply_seller_edits(draft_v2, {"final_price_inr": 2100})` | `draft_version=3`, `seller_approved_version=None`, `status="DRAFT"` | Edit invalidates old signature |

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`CONFIG`), `L1.4` (`resolve_within_base`), `L5.1` (`MultimodalProductRecord`, `ContradictionRecord`, `ProvenanceSource`), `L6.0a` (`CostBreakdownInput`, `PricingSummary`, `calculate_pricing`).
- **Who Uses This Brick Next:** `api/schemas.py` (`L6.1`), `api/server.py` (`L6.6b`), `eval/test_phase1_phase2_phase3.py` (`L6.14b`).

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why pure builder class separated from FastAPI?** Keeps business rules trivially testable offline without HTTP, SQLite, or GPUs.
- **Brutally Honest Code Audit:**
  1. `apply_seller_edits` (`line 195`) doesn't validate `final_price_inr > 0` before `CatalogueDraft.model_validate(data)` runs, so callers get a Pydantic error rather than a `PublishGateError`.
  2. `content_hash` (`line 110`) is computed but not yet checked against a seller-submitted hash during `approve_draft` (only `draft_version` integer is checked).
- **2 MNC Interview Questions & Strong Answers:**
  - *Q1: Why check `get_save_blockers` in BOTH `approve_draft` AND `finalize_local_listing`?* **A:** Defense in depth—even if a draft was mutated or re-hydrated from disk between approval and final save, the save gate still catches missing fields, conflicts, or below-floor prices.
  - *Q2: Why track `field_provenance` per field inside the draft?* **A:** It lets auditors and UIs distinguish AI guesses from `human_confirmed` values, preventing AI drift from silently overwriting seller truth.

### Section 9: Hands-On Break-It & Rebuild-It Lab
- **Break-It Experiment:** Approve `draft_v1`, call `apply_seller_edits(draft_v1, {"final_price_inr": 2100})`, then call `finalize_local_listing` directly — confirm `PublishGateError` blocks saving unapproved v2.
- **Rebuild-From-Scratch Target:** `get_save_blockers` + `approve_draft` (`lines 233–267`).

### Section 10: Mastery Check
1. What happens to `seller_approved_version` when a seller edits `description_en` on an approved draft?
   <details><summary>Reveal Answer</summary>It resets to `None`, `status` returns to `"DRAFT"`, and `draft_version` increments by 1 so the seller must re-approve the updated copy.</details>
2. Which contradiction severity blocks approval?
   <details><summary>Reveal Answer</summary>`not c.resolved and c.severity == "high"` (`line 239`).</details>
3. Why does `LocalListingRecord` always initialize `external_marketplace_status = "NOT_SUBMITTED"`?
   <details><summary>Reveal Answer</summary>Because System 5 only writes locally; real ONDC Beckn submission is a separate future adapter.</details>

