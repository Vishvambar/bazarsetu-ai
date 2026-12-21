# Level 6.6b — API Server Part F: Security Defaults, Drafts, Pricing & Observability (`api/server.py`)

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.6b — API Server Part F: Private Defaults, Draft Lifecycle, Pricing & Observability`
- **Strict Prerequisites:** `L1.6`, `L6.0a`, `L6.0b`, `L6.1`–`L6.6`
- **Exact Source Scope:** `api/server.py` — Security & storage helpers (`lines 126–245`), updated `approve_product_listing` (`lines 737–815`), updated `publish_artisan_listing` & scoped listing routes (`lines 1006–1182`), System 5/6/Observability routes (`lines 1780–2074`)
- **What You Will Own After This Level:**
  - Explain how private-by-default `/storage/*`, upload size caps, `X-Seller-Id` scoping, and optional `BAZARSETU_API_KEY` protect seller data.
  - Trace the full HTTP seller flow from `POST /api/v1/drafts/{pid}` through `409 Conflict`, resolution, `approve`, and idempotent `save-local`.
  - Explain how `WeakKeyDictionary` GPU locks and `DurableStore` survive restarts cleanly.

### Section 2: Plain-English Mental Model (Zero Jargon First)
Before our hardening pass, the API left the shop's back door propped open: anyone could browse `/storage/active_listings.json`, upload a 10 GB file, overwrite another seller's listing, or see a fake `"PUBLISHED_ON_ONDC"` badge. Part F installs **lockable front doors, tenant keycards (`X-Seller-Id`), a luggage weight scale (`25 MB` streaming cap), a honest receipt stamp (`LOCAL_LISTING_SAVED / NOT_SUBMITTED`), and the draft/approval/pricing counter**.

*What breaks without it:* Private seller uploads/audio/DB are publicly readable, cross-seller deletes succeed, and the backend lies about external marketplace publication.

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`hmac.compare_digest`:** Constant-time string comparison prevents timing side-channel leaks when checking `X-API-Key`.
- **Streaming Upload Limit (`_save_upload_limited`):** Reads 1 MiB chunks and unlinks the partial temp file immediately with HTTP `413` if exceeded—never buffers an unbounded file into RAM.
- **`weakref.WeakKeyDictionary`:** Maps live `asyncio.AbstractEventLoop` objects to their lock; when a test/worker loop closes and is GC'd, its entry auto-cleans (no memory leak or `id()` reuse bug).
- **HTTP `409 Conflict`:** Correct REST status code when a valid request cannot proceed due to current resource state (unresolved conflict or stale `draft_version`).

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Headers:** Optional `X-Seller-Id` (validated via `safe_path_segment`, defaults to `"default_artisan"`), optional `X-API-Key` (enforced only if `BAZARSETU_API_KEY` env var is set).
- **New Routes:**
  - `GET /storage/{subpath:path}` → serves ONLY `products/<id>/(marketplace|thumbnails)/<file>`; blocks everything else with `403`.
  - `GET /uploads/{subpath:path}` → always `403`.
  - `POST /api/v1/drafts/{product_id}` → `DraftBuildRequest` → `DraftResponse` (`draft` + `blockers`).
  - `GET /api/v1/drafts/{product_id}` → `DraftResponse`.
  - `PATCH /api/v1/drafts/{product_id}` → `DraftEditRequest` → `DraftResponse`.
  - `POST /api/v1/drafts/{product_id}/approve` → `DraftApproveRequest` → `200` or `409`.
  - `POST /api/v1/drafts/{product_id}/save-local` → `LocalListingSaveResponse` (`LOCAL_LISTING_SAVED`, `NOT_SUBMITTED`).
  - `POST /api/v1/pricing/calculate` → `PricingCalculateRequest` → `PricingCalculateResponse`.
  - `GET /api/v1/observability/events` → `ObservabilityEventsResponse`.

### Section 5: Exhaustive Block-by-Block Code Walkthrough
- **Lines 126–145 (`_check_api_key`, `_resolve_seller_id`):** Enforces `BAZARSETU_API_KEY` when configured via `hmac.compare_digest` (`401`), sanitizes `X-Seller-Id` via `safe_path_segment` (`400`).
- **Lines 147–177 (`_save_upload_limited`, `_assert_within_storage_root`):** Streams uploads with `413` enforcement and validates `views`/`image_path` resolve strictly inside `CONFIG.storage_root` (`400`).
- **Lines 179–206 (`serve_public_storage_asset`, `block_private_uploads`):** Replaces open `StaticFiles` mounts with an explicit 4-segment allowlist (`products/<pid>/marketplace|thumbnails/<file>`). Blocks `active_listings.json`, `bazarsetu.db`, `original/`, `audio/`, `metadata/` with `403`.
- **Lines 231–254 (`get_durable_store`, `_get_system2_gpu1_lock`):** Rebinds `DurableStore` cleanly if `CONFIG.storage_root` changes (great for isolated tests) and keys GPU 1 locks via `WeakKeyDictionary`.
- **Lines 737–815 (`approve_product_listing`):** No longer calls `init_bundle()` before verifying existence (404 leaves zero stray folders). Supports exact `req.asset_id` lookup or newest file by `st_mtime`, writes atomically, and logs to `DurableStore.record_approval`.
- **Lines 1006–1182 (`publish_artisan_listing` / listing CRUD):** Stamps `LOCAL_LISTING_SAVED` + `NOT_SUBMITTED`, enforces cross-seller ownership (`403`), mirrors into `DurableStore`, and merges `CATALOG_DB` + SQLite on read.
- **Lines 1780–2074 (Drafts / Pricing / Observability):** `_load_or_fuse_system4` auto-runs S4 fuse if `system4_multimodal.json` isn't generated yet. `_load_draft` reads SQLite first with JSON fallback. Approve/save translate `PublishGateError` into HTTP `409 Conflict` carrying the exact `blockers` array. `save-local` writes idempotently to both `CATALOG_DB` and `DurableStore`.

### Section 6: Step-by-Step Concrete Dry-Run Trace Table
| Step | Line(s) | HTTP Request | Status / Response | Why |
|---|---|---|---|---|
| 1 | 179–196 | `GET /storage/active_listings.json` | `403 Forbidden` | Private metadata blocked |
| 2 | 1797–1846 | `POST /api/v1/drafts/demo_saree_01` | `200`, `blockers=["Unresolved blocking conflict(s): conflict_material_family"]` | Auto-fuses S2+S3 |
| 3 | 1925–1973 | `POST /api/v1/drafts/demo_saree_01/approve` | `409 Conflict` | Gate blocks unresolved conflict |
| 4 | 1747–1777 | `POST /api/v1/system4/resolve/demo_saree_01` | `200` | Seller confirms `"Silk"` |
| 5 | 1797–1846 | `POST /api/v1/drafts/demo_saree_01` | `200`, `blockers=[]` | Conflict cleared |
| 6 | 1925–1973 | `POST /api/v1/drafts/demo_saree_01/approve` | `200` | Approved exact `draft_version` |
| 7 | 1976–2034 | `POST /api/v1/drafts/demo_saree_01/save-local` (×2) | `200`, `LOCAL_LISTING_SAVED`, `NOT_SUBMITTED` | Idempotent SQLite upsert |

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.4`, `L1.6`, `L6.0a`, `L6.0b`, `L6.1`–`L6.6`.
- **Who Uses This Brick Next:** `eval/test_phase1_phase2_phase3.py` (`L6.14b`) and the Kaggle live smoke test (`docs/blueprint_execution/02_MANUAL_VERIFICATION_RUNBOOK.md`).

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why optional `X-Seller-Id` + `BAZARSETU_API_KEY`?** Preserves zero-friction local/Flutter demo UX while enforcing hard tenant isolation whenever keys/headers are configured.
- **Brutally Honest Code Audit:**
  1. `X-Seller-Id` is a trusted header unless paired with signed JWT/session tokens — real multi-user production MUST verify seller identity server-side via auth tokens.
  2. Dual-writing both `CATALOG_DB` JSON and SQLite `DurableStore` is transitional; pilot should retire `active_listings.json` once all readers use SQLite directly.
- **2 MNC Interview Questions & Strong Answers:**
  - *Q1: Why return `409 Conflict` instead of `400 Bad Request` on stale draft approval?* **A:** The request payload is syntactically valid; it conflicts with the server's current resource state (`draft_version` or unresolved contradiction).
  - *Q2: Why replace `StaticFiles` with a custom `GET /storage/{subpath}` route?* **A:** Mounting `CONFIG.storage_root` directly exposes sensitive originals, audio, SQLite files, and catalog JSON; an explicit allowlist enforces least-privilege access.

### Section 9: Hands-On Break-It & Rebuild-It Lab
- **Break-It Experiment:** Set `BAZARSETU_API_KEY=secret123` and hit `GET /api/v1/observability/events` without the header — verify HTTP `401`.
- **Rebuild-From-Scratch Target:** `serve_public_storage_asset` (`lines 179–201`) + `_save_upload_limited` (`lines 147–165`).

### Section 10: Mastery Check
1. Which subfolders under `products/<pid>/` are publicly served by `/storage/*`?
   <details><summary>Reveal Answer</summary>Only `marketplace` and `thumbnails` (`_PUBLIC_PRODUCT_FOLDERS`). `original`, `audio`, `cutouts`, `masks`, and `metadata` are blocked with `403`.</details>
2. What happens when `seller_b` calls `DELETE /api/v1/bpp/listings/cat_s1` owned by `seller_a`?
   <details><summary>Reveal Answer</summary>HTTP `403 Forbidden`.</details>
3. Why does `get_durable_store()` compare `durable_store_path != target`?
   <details><summary>Reveal Answer</summary>So if tests or runtime config swap `CONFIG.storage_root`, the app transparently closes the old handle and opens the new SQLite DB.</details>

