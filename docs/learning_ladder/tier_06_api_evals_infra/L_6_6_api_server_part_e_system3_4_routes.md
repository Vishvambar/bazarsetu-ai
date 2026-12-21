# Level 6.6 — API Server Part E: System 3 Voice & System 4 Fusion Routes (`api/server.py`, Lines 1290–1449)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.6 — API Server Part E: System 3 & System 4 Routes`
- **Strict Prerequisites:** `L4.8` (`System3VoiceEngine`), `L5.4` (`fuse_product_modalities`), `L5.5` (`resolve_multimodal_record`), `L6.1`–`L6.5`
- **Exact Source Scope:** `api/server.py` Part E (`Lines 1621–1777` — System 3 voice & System 4 fuse/resolve routes)
- **What You Will Own After This Level:**
  1. Trace the **cleanest concurrency pattern in the repo**: Phase 1 Groq I/O runs on `executor` (NO GPU 1 lock) → Phase 2 runs under `gpu1_lock` + `system2_executor` *only* when `Gemma4VoiceExtractor.is_llm_ready` is `True`!
  2. Trace exact HTTP error mappings (`400` traversal/bad ext, `504` ASR timeout, `503` ASR upstream error, `404` missing S2/S3/S4 files).
  3. Catch real temp-cleanup and multipart-size issues.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Part E finishes the API shell by giving the mobile app 3 crisp endpoints:
- **`/api/v1/system3/voice/{product_id}`:** Upload 1+ voice clips (with optional `step_labels`) → validates, archives, transcribes without blocking GPU 1, extracts attributes (borrowing GPU 1 *only* if Gemma 4 is already loaded!), and saves `system3_voice.json`.
- **`/api/v1/system4/fuse/{product_id}`:** Combines saved Vision + Voice into `system4_multimodal.json`, flagging any conflicts.
- **`/api/v1/system4/resolve/{product_id}`:** Records the seller's final decisions onto `system4_multimodal.json` (`human_confirmed`, `1.0`).

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Fail-Fast Boundary Validation (`safe_path_segment` → HTTP 400):** Unlike `/system2/analyze` (`L6.5`), all three endpoints here validate `product_id` *immediately* at the top and return HTTP `400 Bad Request` before touching disk or temp folders!
- **Mapping Domain Exceptions to HTTP Semantics:**
  - `ASRTimeoutError` → `504 Gateway Timeout` (client may retry!)
  - `ASRUpstreamError` → `503 Service Unavailable` (provider/config issue)
  - `ValueError` → `400 Bad Request` (unsupported audio extension/unsafe segment)
  - `FileNotFoundError` → `404 Not Found` (missing prerequisites)

---

### Section 4: Exact Inputs, Outputs & Data Shapes
| Route | Method | Input | Success Output |
| :--- | :---: | :--- | :--- |
| `/api/v1/system3/voice/{product_id}` | `POST` | Multipart `files` (`1+` audio) + optional `step_labels` | `200` `System3VoiceResponse` |
| `/api/v1/system4/fuse/{product_id}` | `POST` | Path param `product_id` | `200` `System4FuseResponse` |
| `/api/v1/system4/resolve/{product_id}` | `POST` | `System4ResolveRequest` (`answers`) | `200` `System4ResolveResponse` |

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `process_system3_voice` (`1295–1394`)
```python
# Lines 1301–1394 (core flow)
    try:
        safe_pid = safe_path_segment(product_id, "product_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    ...
    try:
        # 1. Buffer uploaded clips to temp_uploads/s3_{safe_pid}_{uuid}{ext}
        # 2. Pair optional step_labels[idx] (stripped, empty -> None)
        # 3. Phase 1 on normal threadpool (NO GPU 1 lock held!)
        try:
            rejected, segments, step_transcripts, detected_language = await loop.run_in_executor(
                executor, lambda: engine.archive_and_transcribe(safe_pid, clip_inputs)
            )
        except ASRTimeoutError as exc: raise HTTPException(status_code=504, detail=str(exc))
        except ASRUpstreamError as exc: raise HTTPException(status_code=503, detail=str(exc))
        except ValueError as exc: raise HTTPException(status_code=400, detail=str(exc))

        if rejected is not None:
            return System3VoiceResponse(product_id=safe_pid, status=rejected.status, quality_code=rejected.quality_code, seller_message=rejected.seller_message, result=rejected)

        # 4. Phase 2: lock GPU 1 ONLY if Gemma 4 is loaded!
        needs_gpu1 = isinstance(engine.extractor, Gemma4VoiceExtractor) and engine.extractor.is_llm_ready
        if needs_gpu1:
            gpu1_lock = _get_system2_gpu1_lock()
            async with gpu1_lock:
                out = await loop.run_in_executor(system2_executor, lambda: engine.extract_and_persist(safe_pid, segments, step_transcripts, detected_language))
        else:
            out = await loop.run_in_executor(executor, lambda: engine.extract_and_persist(safe_pid, segments, step_transcripts, detected_language))
        return System3VoiceResponse(...)
    finally:
        # Unlink every temp file cleanly
```

#### `fuse_system4_product` (`1397–1419`) & `resolve_system4_conflicts` (`1422–1449`)
```python
# Lines 1397–1449 (core flow)
async def fuse_system4_product(product_id: str):
    safe_pid = safe_path_segment(product_id, "product_id") # else 400
    try:
        record = await loop.run_in_executor(executor, lambda: fuse_product_modalities(safe_pid, storage_root=CONFIG.storage_root))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return System4FuseResponse(product_id=safe_pid, result=record)

async def resolve_system4_conflicts(product_id: str, req: System4ResolveRequest):
    safe_pid = safe_path_segment(product_id, "product_id") # else 400
    try:
        record = await loop.run_in_executor(executor, lambda: resolve_multimodal_record(safe_pid, req.answers, storage_root=CONFIG.storage_root))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return System4ResolveResponse(product_id=safe_pid, result=record)
```

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Voice Upload (Gemma 4 Loaded) → Fuse → Resolve
| Step | Line(s) | Route | Pool / Lock | Status |
| :---: | :---: | :--- | :--- | :---: |
| 1 | `1340–1343` | `/system3/voice/p1` Phase 1 | `executor` (NO lock) | Archives & transcribes via Groq |
| 2 | `1361–1371` | `/system3/voice/p1` Phase 2 | `gpu1_lock` + `system2_executor` | Runs Gemma 4 text extraction, persists JSON |
| 3 | `1412–1419` | `/system4/fuse/p1` | `executor` | `200`, merges S2 + S3 |
| 4 | `1436–1446` | `/system4/resolve/p1` | `executor` | `200`, marks `human_confirmed` |

#### Failure Path — Groq Timeout & Missing Records
| Step | Line(s) | Scenario | HTTP Status | Why |
| :---: | :---: | :--- | :---: | :--- |
| 1 | `1344–1345` | Groq stalls `> 25s` | `504` | `ASRTimeoutError` caught |
| 2 | `1346–1347` | `GROQ_API_KEY` missing | `503` | `ASRUpstreamError` caught |
| 3 | `1415–1416` | `/fuse/new_pid` before S2/S3 | `404` | `FileNotFoundError` caught |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L4.4`, `L4.7`, `L4.8`, `L5.4`, `L5.5`, `L6.1`, `L6.2`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.14` (`test_system4_fusion.py`), `L6.16` (`start_api_tunnel.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Synchronous HTTP `200` on System 3/4 vs `202` async jobs:* Groq Whisper Turbo + rule/text extraction finishes quickly (~1–2s) and System 4 takes `< 5 ms`, so synchronous `200` simplifies Flutter retry UX cleanly.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Doesn't reject mismatched `len(step_labels) != len(files)`:** Extra labels are ignored; missing labels silently become `None`.
  2. **No upload size limit during `shutil.copyfileobj` (line 1326):** Pre-ASR `25 MB` check only runs *after* writing the entire upload to `temp_uploads/`!
  3. **Slight bug in `needs_gpu1` race:** `is_llm_ready` is checked *outside* `gpu1_lock`; safe in practice because `_llm` transitions `None → loaded` monotonically once and never unloads, though if `engine.extractor` ran during unloading it would matter.
  4. **Notice `process_system3_voice` returns HTTP `200` even for `status="quality_rejected"`:** Intentional (structured seller message without HTTP error handling headaches), though clients must inspect `body.status` rather than HTTP status alone!
  5. **Minor:** `except ValueError` catch on line 1348 could be confused with other internal `ValueError`s (e.g., bad `json.loads`!).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why does `process_system3_voice` catch `ASRTimeoutError` BEFORE `ASRUpstreamError`?"*
     **A:** `ASRTimeoutError` is a subclass of `ASRUpstreamError` (`L4.4`). Putting the broader base class first would swallow timeouts as `503` instead of returning the more actionable `504 Gateway Timeout`.
  2. **Q:** *"Why should multipart uploads enforce a streaming byte limit instead of checking `file.stat().st_size` after `shutil.copyfileobj`?"*
     **A:** Without a streaming byte counter, an attacker (or stuck mobile upload) can exhaust container disk space with a multi-GB request body before your validation code ever executes!

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Send `POST /api/v1/system3/voice/..%2Fevil` (or `product_id="bad/id"` via `TestClient`) and `POST /api/v1/system4/fuse/nonexistent_id`—verify `400` and `404` responses!
- **Rebuild-From-Scratch Target:** Add a streaming 25 MB copy helper `_save_upload_limited(upload_file, dest_path, max_bytes)` so oversized audio/image uploads abort immediately with HTTP `413 Payload Too Large`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `process_system3_voice` check `engine.extractor.is_llm_ready` before grabbing `gpu1_lock`?
   <details><summary>Reveal Answer</summary>When Gemma 4 isn't loaded, `Gemma4VoiceExtractor` falls back to CPU-only `RuleBasedVoiceExtractor`, so grabbing `gpu1_lock` and queuing on the 1-thread `system2_executor` would wastefully serialize voice requests behind System 2.</details>
2. **Code-Trace:** If `system3/voice/p1` receives a silent `.wav` file, what HTTP status code and `body["status"]` are returned?
   <details><summary>Reveal Answer</summary>HTTP `200 OK` with `body["status"] == "quality_rejected"` and `body["quality_code"] == "AUDIO_SILENT"`.</details>
3. **Production Failure:** A caller forgets `files` and sends 1 valid `.wav` file with `step_labels=["name", "pricing"]`. What happens?
   <details><summary>Reveal Answer</summary>`step_labels[0]` (`"name"`) is attached to the clip; `"pricing"` is silently ignored because the loop only iterates over `files` (lines 1320–1334).</details>

---
### v3.1 Surgical Code Sync (`api/server.py`, Lines 1621–1777)
- **Streaming Audio Upload Cap (`line 1653`):** `process_system3_voice` replaces unbounded `shutil.copyfileobj` with `_save_upload_limited(upload, tmp_path, MAX_AUDIO_UPLOAD_BYTES)` (returns HTTP `413` over 25 MB).
- **Continuation:** System 5/6/Observability routes (`lines 1780–2074`) are documented in full in [L_6_6b_api_server_part_f_drafts_pricing_obs.md](L_6_6b_api_server_part_f_drafts_pricing_obs.md).

