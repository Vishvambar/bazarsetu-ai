# Level 6.5 — API Server Part D: System 2 Async Pipeline & GPU 1 Serialization (`api/server.py`, Lines 889–1289)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.5 — API Server Part D: System 2 Pipeline & GPU 1 Serialization`
- **Strict Prerequisites:** `L3.1`–`L3.11` (all System 2 modules), `L6.1`–`L6.4`
- **Exact Source Scope:** `api/server.py` Part D (`Lines 1207–1619` — System 2 helpers, GPU 1 serialized pipeline, analyze/status/verify/duplicate-search routes)
- **What You Will Own After This Level:**
  1. Trace **dual-GPU async orchestration**: GPU 1 (`Gemma 4` + optional escalation) serialized behind `gpu1_lock` + `system2_executor`, immediately followed by GPU 0 (`SigLIP` grounding + duplicate search + MCQ generation) on `executor`!
  2. Understand **cross-thread coroutine scheduling** (`asyncio.run_coroutine_threadsafe`) when System 1's background thread auto-triggers System 2.
  3. Spot real **security & concurrency flaws** (`req.views` and `req.image_path` arbitrary file read vulnerability!, `asyncio.create_task` dropped reference risk, non-atomic JSON writes, `SYSTEM2_JOBS_DB` lost on restart).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Part D is the **air-traffic controller coordinating both GPUs** for System 2:
1. A request lands on `/api/v1/system2/analyze` (or System 1 auto-triggers it). If that exact `product_id` is *already* queued or running, it replies `deduplicated=True` immediately instead of wasting GPU cycles twice!
2. First leg (**GPU 1 lane — strictly 1 plane on the runway at a time!**): acquires `gpu1_lock`, runs Gemma 4 on `system2_executor`, and runs a second high-res zoom pass if `should_escalate_label()` fires.
3. Second leg (**GPU 0 lane — lock released so the next product can immediately use GPU 1!**): runs SigLIP ONDC taxonomy grounding, searches the duplicate index, generates 2–5 seller MCQs, saves `metadata/system2_intelligence.json`, and marks the job `completed`.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Pipeline Overlap (GPU 1 → GPU 0 Handoff):** Releasing `gpu1_lock` *before* running SigLIP on GPU 0 lets Product B start Gemma 4 on GPU 1 while Product A finishes SigLIP grounding & disk I/O on GPU 0!
- **`asyncio.run_coroutine_threadsafe(coro, loop)`:** You **cannot** call `asyncio.create_task()` from a synchronous worker thread (`_run_pipeline_job`). `run_coroutine_threadsafe` safely submits the coroutine onto `MAIN_EVENT_LOOP`.
- **In-Flight Deduplication:** Checking `existing["status"] in (QUEUED, PROCESSING)` before scheduling prevents accidental double-taps on mobile networks from flooding GPU 1.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
| Route | Method | Status | Key Behavior |
| :--- | :---: | :---: | :--- |
| `/api/v1/system2/analyze` | `POST` | `202` | Deduplicated async dispatch (`System2AnalyzeResponse`) |
| `/api/v1/system2/status/{product_id}` | `GET` | `200`/`404` | Returns status, `result`, `export_domain_code`, `duplicate_matches`, `verification_questions`, `catalog_specs` |
| `/api/v1/system2/verify/{product_id}` | `POST` | `200`/`404` | Applies seller MCQ answers onto `result` + persists JSON |
| `/api/v1/system2/search-duplicates` | `POST` | `200`/`400` | Encodes image via GPU 0 SigLIP & queries `VisualDuplicateIndex` |

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Helpers (`_safe_product_subpath`, `_resolve_system2_views`)
```python
# Lines 894–925
def _safe_product_subpath(product_id: str, *subparts: str) -> Path:
    products_base = os.path.realpath(os.path.abspath(str(CONFIG.storage_root / "products")))
    safe_pid = safe_path_segment(product_id, "product_id")
    safe_subs = [safe_path_segment(p, "subpath") for p in subparts]
    fullpath = os.path.normpath(os.path.join(products_base, safe_pid, *safe_subs))
    if not fullpath.startswith(products_base + os.sep):
        raise ValueError(f"Unsafe product path: {fullpath}")
    return Path(fullpath)

def _resolve_system2_views(product_id: str, explicit_views: Optional[Dict[str, str]]) -> Dict[str, str]:
    if explicit_views:
        return dict(explicit_views)
    product_root = _safe_product_subpath(product_id)
    for folder_name in ("marketplace", "cutouts", "original"):
        sub = product_root / folder_name
        if sub.exists():
            candidates = sorted([p for p in sub.iterdir() if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
            if candidates:
                return {"front_view": str(candidates[0])}
    raise FileNotFoundError(...)
```
- **Lines 907–908:** Notice `explicit_views` bypasses `_safe_product_subpath`! *(See Code Audit!)*
- **Lines 910–919:** Prefers clean Studio `marketplace/` → `cutouts/` → raw `original/` (most recently modified file).

#### Core Async Pipeline (`_execute_system2_pipeline`)
```python
# Lines 927–1083 (key flow)
    async with gpu1_lock:
        pred, did_escalate = await loop.run_in_executor(system2_executor, _gpu1_predict_and_escalate)

    # Lock released! Next product can enter GPU 1 while this one finishes on GPU 0:
    grounded_pred, export_domain, dup_matches, mcqs = await loop.run_in_executor(executor, _gpu0_ground_and_index)

    # Persist metadata/system2_intelligence.json & update SYSTEM2_JOBS_DB[product_id] = COMPLETED
```
- Inside `_gpu0_ground_and_index`: gracefully degrades on two nested `try/except` blocks—if SigLIP priors fail, re-runs `grounder.ground(..., compute_priors=False)`; if duplicate search fails, logs warning and keeps `dup_matches=[]`!

#### Scheduling, Auto-Trigger & Routes (`1086–1289`)
- **`_schedule_system2_background` (`1086–1115`):** Deduplicates active `QUEUED`/`PROCESSING` jobs, creates initial entry, uses `run_coroutine_threadsafe` when called from a sync thread (`_run_pipeline_job`) or `asyncio.create_task` when called inside an async route.
- **`_maybe_auto_trigger_system2` (`1117–1135`):** Fires if `SYSTEM2_AUTO_TRIGGER == "1"` **OR** `system2_engine is not None`!
- **`verify_system2_mcqs` (`1196–1235`):** Calls `apply_mcq_answers()`, merges `catalog_specs`, updates `SYSTEM2_JOBS_DB`, and patches `metadata/system2_intelligence.json`.
- **`search_visual_duplicates` (`1238–1288`):** Accepts either explicit `image_path` or resolves stored view for `product_id`, encodes on GPU 0 via `executor`, and queries `VisualDuplicateIndex`.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — 2 Concurrent Requests (`prod_1` & `prod_2`) + Duplicate `prod_1`
| Step | Line(s) | Action | State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `1148–1158` | 2nd `POST /analyze` for `prod_1` while `QUEUED` | `202`, `deduplicated=True` | Skips redundant GPU 1 run |
| 2 | `969–972` | `prod_1` holds `gpu1_lock`, `prod_2` waits | `max_in_flight == 1` | Safe `llama.cpp` serialization |
| 3 | `972 → 1028` | `prod_1` releases lock & runs GPU 0 SigLIP | `prod_2` enters GPU 1 immediately! | Dual-GPU pipelining |
| 4 | `1034–1069` | Persist `system2_intelligence.json` | `status="completed"` | Ready for polling, MCQs & System 4 |

#### Failure / Edge Path — Unsanitized `image_path` / Missing `product_id`
| Step | Line(s) | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `1177–1178` | `GET /status/unknown` | `404 Not Found` | Not in `SYSTEM2_JOBS_DB` |
| 2 | `1249–1267` | `POST /search-duplicates {"image_path": "/etc/passwd"}` | Tries to open `/etc/passwd` with PIL! | Arbitrary local path accepted (no containment check!) |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1`–`L3.11`, `L6.1`, `L6.2`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.11` (`verify_system2_kaggle_fullstack.py`), `L6.13` (`test_system2_api_concurrency.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Releasing `gpu1_lock` before GPU 0 SigLIP work vs holding one global lock for the whole pipeline:* Overlaps GPU 1 LLM inference on request `N+1` with GPU 0 SigLIP/disk work on request `N`.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Arbitrary file read via `req.views` (line 907) and `req.image_path` (line 1249):** Neither is restricted inside `CONFIG.storage_root`! A malicious caller can probe local image paths anywhere on the server. (Should reject absolute paths outside `storage_root` in production.)
  2. **Race window in `analyze_product_system2` (lines 1148–1160):** Check-then-set on `SYSTEM2_JOBS_DB` works single-threaded on the asyncio event loop here (no `await` between check and insert!), good—but `_schedule_system2_background(..., from_thread=True)` called from multiple System 1 threads has NO lock around `SYSTEM2_JOBS_DB`!
  3. **`asyncio.create_task` without storing a strong reference (line 1113):** CPython docs warn unreferenced tasks can technically be garbage-collected mid-execution! Store in a background `set()` with `add_done_callback(tasks.discard)`.
  4. **Doesn't check `safe_path_segment(product_id)` in `analyze_product_system2` before returning `202`:** Traversal `product_id` returns `202 Accepted` and only fails asynchronously inside `_execute_system2_pipeline`!
  5. **Auto-trigger subtle surprise (line 1121):** `or (system2_engine is not None)` means even if `SYSTEM2_AUTO_TRIGGER=0`, once *any* System 2 endpoint lazy-loads the engine, *every* future System 1 upload starts auto-triggering System 2!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is there no race condition between `existing = SYSTEM2_JOBS_DB.get(...)` and setting `QUEUED` inside `async def analyze_product_system2`?"*
     **A:** Cooperative multitasking! On a single `asyncio` event loop, no other coroutine can execute until control yields at an `await`. Because there is zero `await` between lines 1148 and 1160, the check-and-insert is atomic within the event loop—though it *would* race if called from multiple worker threads (`from_thread=True`).
  2. **Q:** *"What happens in Python 3.12+ if you fire `asyncio.create_task(coro)` and discard the returned `Task` object?"*
     **A:** The event loop holds only a **weak reference** to the task, so GC can cancel/destroy it mid-flight! Always keep a strong reference set (`bg_tasks.add(task); task.add_done_callback(bg_tasks.discard)`).

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Check line 1121 (`_maybe_auto_trigger_system2`): trace what happens if `SYSTEM2_AUTO_TRIGGER="0"` and a test manually sets `api_server.system2_engine = mock_engine` before calling `/api/v1/bpp/studio-image`.
- **Rebuild-From-Scratch Target:** Add a strong-reference background task registry, reject unsafe `product_id` with HTTP `400` at line 1143, and restrict `req.image_path`/`req.views` to `CONFIG.storage_root`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `_execute_system2_pipeline` release `gpu1_lock` right after `_gpu1_predict_and_escalate` completes instead of waiting for `_gpu0_ground_and_index`?
   <details><summary>Reveal Answer</summary>`SigLIP` runs on `cuda:0` and is already thread-safe via its own lock. Releasing `gpu1_lock` early lets the next queued product start Gemma 4 on `cuda:1` concurrently with GPU 0 grounding/duplicate search.</details>
2. **Code-Trace:** If `SYSTEM2_JOBS_DB["p1"]["status"] == System2JobState.PROCESSING` and a caller posts `/analyze` with `force=True`, is it deduplicated?
   <details><summary>Reveal Answer</summary>No—line 1149 checks `and not req.force`, so `force=True` schedules a fresh run even while one is processing.</details>
3. **Production Failure:** A caller posts `/api/v1/system2/analyze` with `product_id="../evil"`. What HTTP status code do they get?
   <details><summary>Reveal Answer</summary>`202 Accepted`! Path validation only runs later inside the background task (`_safe_product_subpath`), where the job quietly flips to `status="failed"`.</details>

---
### v3.1 Surgical Code Sync (`api/server.py`, Lines 1207–1619)
- **Strong Task Refs (`lines 1419–1428`):** `_schedule_system2_background` stores `asyncio.create_task(...)` handles in `_BACKGROUND_TASKS` with `add_done_callback(_BACKGROUND_TASKS.discard)` so tasks are never garbage-collected mid-flight.
- **Path Containment (`lines 1463–1471` & `1573–1575`):** `analyze_product_system2` validates `req.product_id` via `safe_path_segment` and validates every path in `req.views` via `_assert_within_storage_root`; `search_visual_duplicates` validates `req.image_path` via `_assert_within_storage_root` (`400`).

