# Level 6.3 — API Server Part B: Health & System 1 Endpoints (`api/server.py`, Lines 291–665)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.3 — API Server Part B: Health & System 1 Endpoints`
- **Strict Prerequisites:** `L6.2` (`api/server.py` Part A)
- **Exact Source Scope:** `api/server.py` Part B (`Lines 337–815` — `_run_pipeline_job`, health, async upload/batch, polling, SAM 2 refine, exact-asset `approve_product_listing`)
- **What You Will Own After This Level:**
  1. Trace every System 1 REST route—async upload (HTTP 202), multi-angle batch, polling, SAM 2 tap refinement, `"Sahi Hai"` approval, and synchronous studio generation.
  2. Understand why `HEAD /` and `x-forwarded-proto` matter behind Cloudflare/ngrok tunnels and uptime monitors.
  3. Catch real API bugs (unvalidated `product_id`/`filename` in temp uploads, `async def` running blocking `engine.process_single` directly on the event loop in `process_studio_image_sync`!, `refine_segmentation` path/mask errors).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Part B is the **System 1 counter** where Amar's Flutter app hands over photos:
- **Fast ticket counter (`POST /v1/products/upload`, `/upload-batch`):** Gives you a job ticket (`HTTP 202 Accepted`) in milliseconds and tells you *"Come check `/v1/jobs/{job_id}` in 2 seconds!"*
- **Touch-up desk (`POST /v1/jobs/{job_id}/refine`):** Applies a single tap `(norm_x, norm_y)` and re-runs polish + shadow + fidelity check in place.
- **Stamp desk (`POST /v1/products/{product_id}/approve`):** Locks `"APPROVED_SAHI_HAI"` or `"REJECTED_BY_SELLER"` inside the audit JSON.
- **Express counter (`POST /api/v1/bpp/studio-image`):** Waits ~1s and returns the finished studio WebP URL immediately in one round-trip.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`async def` vs `def` in FastAPI (Critical!):**
  - Regular **`def`** endpoints run inside FastAPI's **worker threadpool**—safe for blocking OpenCV/PyTorch calls (`refine_segmentation`, `health_check`).
  - **`async def`** endpoints run directly on the **single main event loop thread**! Calling synchronous blocking `engine.process_single()` inside `async def process_studio_image_sync` **freezes the entire server** (health checks, polling, everything!) for ~1.1s!
- **Reverse Proxy `x-forwarded-proto` Header:** Behind Cloudflare Tunnel or ngrok, FastAPI receives plain `http://` locally even though the user connected over `https://`. Reading `request.headers.get("x-forwarded-proto") == "https"` fixes returned image URLs so Flutter doesn't hit Android/iOS cleartext HTTP blocks!
- **`BackgroundTasks`:** Runs `_run_pipeline_job` *after* sending the `202 Accepted` response—keep in mind FastAPI executes sync `BackgroundTasks` in its threadpool.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
| Route | Method | Status | Key Output |
| :--- | :---: | :---: | :--- |
| `/` | `GET`, `HEAD` | `200` | Service info, `active_listings`, CUDA status |
| `/api/v1/bpp/health` | `GET` | `200` | `status`, `active_listings`, `gallery_batch_processing: true` |
| `/health` | `GET` | `200` | `HealthResponse` (per-GPU VRAM) |
| `/v1/products/upload` | `POST` | `202` | `UploadResponse` (`job_id`, `product_id`, `UPLOADED`) |
| `/v1/products/upload-batch` | `POST` | `202` | `BatchUploadResponse` (1–10 images) |
| `/v1/jobs/{job_id}` | `GET` | `200`/`404` | `JobStatusResponse` |
| `/v1/jobs/{job_id}/refine` | `POST` | `200`/`400`/`404` | Updated `JobStatusResponse` |
| `/v1/products/{product_id}/approve` | `POST` | `200`/`404` | `SellerApprovalResponse` |
| `/v1/products/process-sync` & `/api/v1/bpp/studio-image` | `POST` | `200` | `SyncProcessResponse` (absolute URLs) |

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Health Checks (`291–328`) & Async Uploads (`330–483`)
- **`root_health` (`291–304`):** Supports both `GET` and `HEAD` (required by uptime pingers like UptimeRobot).
- **`bpp_app_health` (`306–313`):** Exposes `"gallery_batch_processing": True` feature flag (commit `eee451d`) so Flutter knows gallery photos undergo System 1 studio processing.
- **`upload_product_image` (`330–383`):** Writes upload stream to `temp_uploads/{job_id}{suffix}`, registers `JOBS_DB[job_id]`, schedules `background_tasks.add_task(_run_pipeline_job, ...)`, returns `202`.
- **`upload_product_batch` (`385–451`):** Validates `1 <= len(files) <= 10`, loops saving each file and queuing independent jobs sharing the same `product_id`.
- **`get_job_status` (`453–483`):** Pure read from `JOBS_DB`, returning `404` if unknown.

#### SAM 2 Tap Refinement (`485–549`) & Seller Approval (`551–587`)
```python
# Lines 490–549 (key lines)
def refine_segmentation(job_id: str, req: TapRefineRequest):
    if job_id not in JOBS_DB: raise HTTPException(404, ...)
    res = JOBS_DB[job_id].get("raw_result")
    if not res or not res.mask_path: raise HTTPException(400, ...)
    engine = get_pipeline_engine()
    dirs = engine.master_manager.init_bundle(res.product_id)
    orig_path = dirs["original"] / f"{res.asset_id}_original{Path(res.marketplace_image_path).suffix}"
    if not orig_path.exists():
        candidates = list(dirs["original"].glob(f"{res.asset_id}_original*"))
        orig_path = candidates[0] if candidates else ... # else 500
    img_bgr = cv2.imread(str(orig_path))
    current_mask = cv2.imread(res.mask_path, cv2.IMREAD_GRAYSCALE)
    refine_res = engine.sam2_refiners[0].refine_tap(img_bgr, current_mask, req.norm_x, req.norm_y, req.is_foreground)
    polish_res = engine.stage_f.process(img_bgr, refine_res.refined_mask)
    render_res = engine.stage_g.render(polish_res.polished_cutout)
    fid_res = engine.stage_h.verify(img_bgr, polish_res.polished_bgr, refine_res.refined_mask)
    cv2.imwrite(...) # overwrites mask, cutout, marketplace, thumb
    job_data["fidelity"] = FidelityInfo(delta_e00=fid_res.delta_e00, boundary_f1=fid_res.boundary_f1, mask_iou=0.98, verified=fid_res.verified)
    return get_job_status(job_id)
```
- **Line 542:** Hardcodes `mask_iou=0.98` after tap refinement!
- **Lines 556–587 (`approve_product_listing`):** Reads the last `*_metadata.json` sorted alphabetically (by random UUID `asset_id` — NOT creation time!), updates `seller_approval_status` to `"APPROVED_SAHI_HAI"` or `"REJECTED_BY_SELLER"`, and writes back!

#### Sync Studio Bridge (`589–664`)
```python
# Lines 589–664 (key lines)
@app.post("/v1/products/process-sync", ...)
@app.post("/api/v1/bpp/studio-image", ...)
async def process_studio_image_sync(request: Request, file: UploadFile = File(...), catalog_id: Optional[str] = Form(None), force: bool = Form(True)):
    base_url = str(request.base_url).rstrip("/")
    if request.headers.get("x-forwarded-proto") == "https" and base_url.startswith("http://"):
        base_url = "https://" + base_url[len("http://"):]
    ...
    res = engine.process_single(temp_file, product_id=catalog_id, force=force)
    if res.status == "COMPLETED":
        _maybe_auto_trigger_system2(product_id=catalog_id, front_path=res.marketplace_image_path or res.cutout_path or res.original_path)
    return SyncProcessResponse(..., fidelity=FidelityInfo(..., mask_iou=0.96, ...))
```
- **Line 628:** Calls blocking GPU/CPU `engine.process_single(...)` straight inside an `async def` handler!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Flutter Calls `/api/v1/bpp/studio-image` Over Cloudflare HTTPS Tunnel
| Step | Line(s) | Action | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `609–611` | Rewrite `base_url` | `http://...trycloudflare.com` → `https://...` | Honors `x-forwarded-proto: https` |
| 2 | `621–628` | Save temp file & call `process_single` | `res.status="COMPLETED"` | Runs System 1 Stages A–H |
| 3 | `638–642` | `_maybe_auto_trigger_system2` | Queues GPU 1 analysis async | Zero extra wait for Flutter! |
| 4 | `644–661` | Return `SyncProcessResponse` | `200 OK` with absolute `https://` URLs | Ready for `Image.network()` |

#### Failure Path — Unknown `job_id` & Unsanitized `suffix`
| Step | Line(s) | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `463–464` | `GET /v1/jobs/nope` | `404 Not Found` | Not in `JOBS_DB` |
| 2 | `351` | Upload filename `"evil.jpg/../../x"` | `Path(...).suffix` = `""` (empty) → `.jpg` — wait, `suffix` doesn't allow `/`, though `.exe` is accepted into `temp_uploads` before Stage A rejects it | No pre-check on upload size or extension |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L6.1`, `L6.2`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.4` (BPP aliases reuse `approve_product_listing` and `refine_segmentation`), `L6.12` (`test_api_endpoints.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Dual async (`202` + poll) AND sync (`200`) endpoints:* Native clients wanting instant feedback use `/upload` + polling; simpler Flutter screen flows use `/studio-image` directly.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Blocking event loop in `async def process_studio_image_sync` (line 628):** Freezes *all* concurrent FastAPI requests (health checks, polling, System 2 status!) during the ~1.1s image pipeline. Fix: change `async def` → `def` or run via `await loop.run_in_executor(executor, ...)`.
  2. **Hardcoded `mask_iou=0.98` (line 542) and `0.96` (line 656)** fake telemetry.
  3. **`approve_product_listing` picks `sorted(meta_files)[-1]` (line 566):** Sorts by *random UUID filename*, not timestamp! On multi-angle products, it approves a random angle!
  4. **No upload size limit while copying `shutil.copyfileobj(file.file, buffer)`:** A 5 GB upload fills disk before Stage A ever sees it!
  5. **`refine_segmentation` doesn't guard `res.marketplace_image_path` being `None` and overwrites live assets without cache-busting query params (`?v=2`):** Flutter `Image.network` can keep showing the old cached WebP!
  6. **Notice `approve_product_listing` calls `init_bundle(product_id)` (line 561):** Even for a non-existent `product_id` (like `"missing_product_xyz"` — we literally saw that empty folder in `storage/products/`!), it creates 7 empty directories *before* returning `404`!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"What happens when you call a synchronous PyTorch/OpenCV function inside a FastAPI `async def` route?"*
     **A:** `async def` executes on the single asyncio event-loop thread. Any blocking CPU/GPU call pauses the entire event loop until it returns—blocking `/health`, polling, and other requests. Either declare the route `def` (threadpool) or offload via `run_in_executor`.
  2. **Q:** *"Why did calling `approve_product_listing("missing_product_xyz")` create empty folders on disk?"*
     **A:** It called `init_bundle(product_id)` (which runs `mkdir(parents=True, exist_ok=True)` on all 7 subdirs) *before* checking whether any `*_metadata.json` existed! Read-only existence checks must never mutate storage.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Check `ls storage/products/missing_product_xyz/` right inside `V3.0`—it's real proof of the `init_bundle()` bug! Then send two simultaneous `POST /api/v1/bpp/studio-image` requests + a `GET /health` and time `/health` latency to watch the event loop block.
- **Rebuild-From-Scratch Target:** Fix `process_studio_image_sync` to run `engine.process_single` via `run_in_executor` and fix `approve_product_listing` to sort metadata by `st_mtime` and avoid calling `init_bundle()`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why is checking `x-forwarded-proto == "https"` necessary behind Cloudflare Tunnel?
   <details><summary>Reveal Answer</summary>The tunnel terminates TLS externally and forwards plain HTTP to `127.0.0.1:8000`. Without honoring `x-forwarded-proto`, FastAPI constructs `http://...` URLs that modern mobile OSes block.</details>
2. **Code-Trace:** In `refine_segmentation`, what `mask_iou` value is stored in `job_data["fidelity"]`?
   <details><summary>Reveal Answer</summary>Hardcoded `0.98` (line 542), regardless of actual mask overlap.</details>
3. **Production Failure:** A product has 3 multi-angle photos uploaded. The seller approves via `/v1/products/{pid}/approve`. Which metadata file gets updated?
   <details><summary>Reveal Answer</summary>Whichever has the lexicographically largest random UUID `asset_id` (`sorted(meta_files)[-1]`, line 566)—NOT necessarily the hero or most recent angle!</details>

---
### v3.1 Surgical Code Sync (`api/server.py`, Lines 337–815)
- **`_run_pipeline_job` (`lines 337–447`):** Removed hardcoded `mask_iou=0.96`; propagates `res.mask_iou`, `res.segmentation_evaluated`, `res.metric_note`; persists finished job and observability event to `DurableStore`.
- **Upload Validation (`lines 488–615`):** `upload_product_image` & `upload_product_batch` validate `product_id` via `safe_path_segment` (`400`) and stream via `_save_upload_limited` (`413`).
- **`get_job_status` (`lines 617–667`):** Falls back to `get_durable_store().get_job(job_id)` when missing from RAM (`JOBS_DB`), surviving server restarts.
- **`refine_segmentation` (`lines 669–735`):** Removed hardcoded `mask_iou=0.98`; propagates real `fid_res` fields.
- **`approve_product_listing` (`lines 737–815`):** Checks `meta_dir.exists()` **before** creating dirs (`404` leaves zero stray folders), supports exact `req.asset_id` (else newest `st_mtime`), writes atomically, and calls `DurableStore.record_approval`.

