# Level 6.4 — API Server Part C: Flutter BPP Bridge & ONDC Listings CRUD (`api/server.py`, Lines 666–888)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.4 — API Server Part C: Flutter BPP Bridge & Listings CRUD`
- **Strict Prerequisites:** `L6.2`, `L6.3` (`api/server.py` Parts A & B)
- **Exact Source Scope:** `api/server.py` Part C (`Lines 816–1205` — sync studio image, BPP upload, honest local listing CRUD, BPP aliases)
- **What You Will Own After This Level:**
  1. Explain the `image_type` routing rule (`"studio"` or `"gallery*"` → System 1 studio pipeline; `"raw"` or `"raw_gallery_*"` → untouched vault archival only).
  2. Trace how publishing an ONDC listing persists to `CATALOG_DB` (`active_listings.json`) AND locks `"PUBLISHED_ON_ONDC"` inside the Product Master metadata.
  3. Spot real bugs (same blocking `async def` issue, `CATALOG_DB` race/no lock, soft-delete `unlist` vs hard-delete `DELETE`, `raw_gallery_0` behavior).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Part C is the **dedicated counter for Amar's Flutter mobile app** speaking the app's exact BPP (Beckn Provider Platform) URLs:
- Upload hero or gallery photo (`gallery_0`, `gallery_1`) → run studio polish automatically (`studio_url`), while `raw` / `raw_gallery_0` save untouched in `original/`.
- Hit *"ONDC par Prakashan Karein"* (`POST /api/v1/bpp/publish`) → writes the finalized listing to the active catalog and stamps the product metadata as `"PUBLISHED_ON_ONDC"`.
- Browse (`GET /listings`), view one (`GET /listings/{id}`), temporarily hide (`POST /unlist`), or permanently remove (`DELETE /listings/{id}`).

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Soft Delete (`UNLISTED`) vs Hard Delete (`del CATALOG_DB[id]`):** `unlist` changes `status = "UNLISTED"` so `GET /listings` hides it while preserving history for re-publishing; `DELETE` removes it from `CATALOG_DB` permanently (leaving `products/{id}/` assets intact on disk).
- **Idempotent HTTP `DELETE`:** Notice `delete_artisan_listing` returns `200` with `{"status": "REMOVED"}` only if present—and implicitly returns `None` (`200 null`!) if missing! (Bug!)
- **Bridge Alias Pattern:** `/api/v1/bpp/products/{product_id}/approve` and `/api/v1/bpp/jobs/{job_id}/refine` delegate directly to `approve_product_listing` and `refine_segmentation`—zero duplicate logic.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
All routes under `/api/v1/bpp/*`. Persists `CATALOG_DB` to `CATALOG_STORE_FILE` (`storage/active_listings.json`).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `bpp_upload_image` (`666–767`)
```python
# Lines 694–763 (core branch)
image_type_norm = (image_type or "studio").strip().lower()
is_studio_or_gallery = (image_type_norm == "studio" or image_type_norm.startswith("gallery"))
if is_studio_or_gallery:
    res = engine.process_single(temp_file, product_id=catalog_id, force=force)
    ...
    if res.status == "COMPLETED" and image_type_norm == "studio":
        _maybe_auto_trigger_system2(product_id=catalog_id, front_path=res.marketplace_image_path or res.cutout_path or res.original_path)
    return BppUploadImageResponse(status="UPLOADED", url=studio_url, ...)
else:
    asset_id = f"asset_{uuid.uuid4().hex[:12]}"
    dest_path, file_hash = engine.master_manager.store_original(catalog_id, temp_file, asset_id)
    public_url = f"{base_url}/storage/{dest_path.relative_to(CONFIG.storage_root).as_posix()}"
    return BppUploadImageResponse(status="UPLOADED", url=public_url, raw_image_url=public_url, studio_image_url=public_url, thumbnail_url=public_url, quality_code="OK", ...)
```
- **Line 696:** Exact logic from commits `835ff6d` & `eee451d`! `"gallery_0"` → processed through System 1 studio pipeline; `"raw_gallery_0"` → saved raw to `original/`!
- **Line 716:** Smart optimization: auto-triggers System 2 *only* on `"studio"` (hero photo), NOT on every extra `gallery_*` angle!

#### `publish_artisan_listing` & Listings CRUD (`769–886`)
```python
# Lines 769–886 (key logic)
async def publish_artisan_listing(listing: ArtisanListingPayload):
    cid = listing.catalog_id
    payload_dict = listing.model_dump()
    payload_dict["status"] = "PUBLISHED"
    payload_dict["published_at_iso"] = datetime.now(timezone.utc).isoformat()
    CATALOG_DB[cid] = payload_dict
    _save_catalog_store()
    # locks seller_approval_status = "PUBLISHED_ON_ONDC" + saves ondc_listing_payload into metadata JSON if present
    return PublishResponse(...)

async def fetch_published_listings() -> dict:
    active = [item for item in CATALOG_DB.values() if item.get("status") == "PUBLISHED"]
    return {"count": len(active), "listings": active}

async def fetch_single_listing(catalog_id: str) -> dict: ... # 404 if missing
async def unlist_artisan_listing(catalog_id: str) -> dict: ... # sets status="UNLISTED", saves store
async def delete_artisan_listing(catalog_id: str) -> dict:
    if catalog_id in CATALOG_DB:
        del CATALOG_DB[catalog_id]; _save_catalog_store()
        return {"status": "REMOVED", "catalog_id": catalog_id}
    raise HTTPException(status_code=404, detail=f"Listing '{catalog_id}' not found.")
```
*(Double-check: great! `delete_artisan_listing` DOES raise `404` on line 868!)*

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Gallery Batch Upload + Publish
| Step | Line(s) | Request | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `694–716` | `image_type="gallery_0"` | Runs System 1 studio, does NOT trigger System 2 | `image_type_norm != "studio"` |
| 2 | `742–763` | `image_type="raw_gallery_0"` | Stores untouched in `original/` | Starts with `"raw"`, not `"gallery"` |
| 3 | `781–804` | `POST /api/v1/bpp/publish` | `status="PUBLISHED"`, saved in `active_listings.json` & metadata | Dual-persisted |

#### Failure / Edge Path — Unlisted Item Still Accessible by Direct ID
| Step | Line(s) | Request | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `845–855` | `POST /listings/c1/unlist` | `status="UNLISTED"` | Hidden from `GET /listings` |
| 2 | `834–838` | `GET /listings/c1` | Still returns `200` with `status="UNLISTED"` | Direct lookup ignores status (useful for draft editing!) |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L6.1`, `L6.2`, `L6.3`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.12` (`test_api_endpoints.py`), Amar's Flutter app.

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *BPP adapter routes inside the same FastAPI server vs separate microservice:* Eliminates extra hop latency and deployment complexity on Kaggle notebooks.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Blocking `engine.process_single` inside `async def bpp_upload_image` (line 698):** Freezes the event loop during hero & gallery uploads!
  2. **No authentication / seller ownership check on `DELETE`, `unlist`, or `publish`:** Anyone with the tunnel URL can delete or modify any artisan's published listing!
  3. **In `else` branch (raw upload, lines 742–763):** Returns `studio_image_url=public_url` and `thumbnail_url=public_url` pointing to the raw uncropped image, which can confuse clients checking `studio_image_url`.
  4. **Same `init_bundle(cid)` bug in `publish_artisan_listing` (line 791):** Creates empty folders if publishing a catalog ID with no uploaded photos.
  5. **Notice `publish_artisan_listing` does NOT read `system4_multimodal.json` or enforce `needs_seller_review == []`!**
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why auto-trigger System 2 only when `image_type_norm == 'studio'` and skip it for `gallery_0` / `gallery_1`?"*
     **A:** Running a 12B VLM on every extra gallery angle multiplies GPU 1 load by 3–5× per product. Analyzing the primary hero photo first gives fast feedback without starving the single-threaded GPU 1 queue.
  2. **Q:** *"What's the biggest security gap across `/api/v1/bpp/publish`, `/unlist`, and `DELETE` right now?"*
     **A:** Zero authentication or tenant scoping (`seller_id` verification). Any client reaching the public Cloudflare URL can overwrite, unlist, or delete any seller's catalog items.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Publish listing `c1` with `needs_seller_review: ["materials[0].material_name"]`, then check `GET /api/v1/bpp/listings`—confirm it publishes live with unresolved review flags!
- **Rebuild-From-Scratch Target:** Add a server-side gate in `publish_artisan_listing` rejecting unresolved conflicts (`409 Conflict`) and offloading `bpp_upload_image`'s `process_single` onto `executor`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `GET /api/v1/bpp/health` return `"gallery_batch_processing": True`?
   <details><summary>Reveal Answer</summary>It acts as a capability flag telling the Flutter app that `gallery_*` uploads are automatically processed through System 1's studio pipeline.</details>
2. **Code-Trace:** Does `image_type="  GALLERY_2 "` run System 1 studio processing, and does it auto-trigger System 2?
   <details><summary>Reveal Answer</summary>Yes to System 1 (`image_type_norm = "gallery_2"` starts with `"gallery"`), NO to System 2 auto-trigger (`image_type_norm == "studio"` is `False`).</details>
3. **Production Failure:** A seller publishes `catalog_id="new_sku"` without uploading any images yet. What side effect happens on disk?
   <details><summary>Reveal Answer</summary>`publish_artisan_listing` calls `engine.master_manager.init_bundle("new_sku")` (line 791), creating 7 empty directories even though no metadata file exists.</details>

---
### v3.1 Surgical Code Sync (`api/server.py`, Lines 816–1205)
- **Non-Blocking Offload (`lines 828–999`):** `process_studio_image_sync` and `bpp_upload_image` now validate `catalog_id` (`400`), stream via `_save_upload_limited` (`413`), and offload `engine.process_single` to `loop.run_in_executor(executor, ...)` so `/health` never stalls.
- **Honest Local Save (`lines 1006–1081`):** `publish_artisan_listing` writes `status="LOCAL_LISTING_SAVED"`, `external_marketplace_status="NOT_SUBMITTED"`, checks seller ownership (`403`), updates metadata atomically, and upserts to `DurableStore`.
- **Scoped Listing CRUD (`lines 1083–1182`):** `fetch_published_listings`, `fetch_single_listing`, `unlist_artisan_listing`, and `delete_artisan_listing` enforce `X-Seller-Id` ownership (`403`) and merge/sync with SQLite.

