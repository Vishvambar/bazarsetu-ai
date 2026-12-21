# Level 6.2 — API Server Part A: App Setup, Singletons, Locks & System 1 Worker (`api/server.py`, Lines 1–290)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.2 — API Server Part A: Setup, Singletons, GPU 1 Lock & Job Runner`
- **Strict Prerequisites:** `L1`–`L5` (entire core & 4 AI engines), `L6.1` (`api/schemas.py`)
- **Exact Source Scope:** `api/server.py` Part A (`Lines 1–336` — imports, CORS, security helpers, private `/storage` & `/uploads`, `DurableStore`, `WeakKeyDictionary` GPU locks, startup)
- **What You Will Own After This Level:**
  1. Explain **why `_SYSTEM2_GPU1_LOCKS` is keyed per `asyncio` event loop ID** (crucial Python 3.10+ async test pattern!).
  2. Trace the full background job state machine inside `_run_pipeline_job` (`UPLOADED → PROCESSING → VALIDATING → COMPLETED | ACTION_REQUIRED | FAILED`) + auto-triggering System 2.
  3. Catch real concurrency/state bugs (`JOBS_DB` in-memory only, `get_system3_engine()` capturing stale `system2_engine=None`, `allow_origins=["*"]`, relative path error risk, hardcoded `mask_iou=0.96`).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Part A is the **front office + machine room switchboard** of our FastAPI server. Before answering a single HTTP call, it:
- Sets up CORS so mobile/web clients can connect and exposes `/storage` & `/uploads` so Flutter's `Image.network()` can download processed photos directly.
- Sets up two separate worker pools:
  - `executor` (normal thread pool for System 1 / SigLIP / file I/O).
  - `system2_executor` (**1 single dedicated thread** named `"system2-gpu1"`!) guarded by a per-event-loop `asyncio.Lock` so `llama.cpp` on GPU 1 *never* runs two calls at once.
- Loads persisted ONDC listings (`storage/active_listings.json`) and lazily creates each AI engine on first use.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Per-Event-Loop `asyncio.Lock` Map (`_SYSTEM2_GPU1_LOCKS[id(loop)]`):** In `pytest`/`unittest.IsolatedAsyncioTestCase`, each test spins up a *brand-new* `asyncio` event loop! Reusing a module-global `asyncio.Lock()` across two loops throws `RuntimeError: ... bound to a different event loop`. Guarding lock creation with a plain `threading.Lock` (`_LOCK_INIT_GUARD`) keyed by `id(loop)` solves it cleanly!
- **Lazy Singletons (`if global_var is None: create()`):** FastAPI can boot locally on a laptop or in unit tests without immediately downloading 12 GB of Gemma 4 or 800 MB of SigLIP weights.
- **Deprecated `@app.on_event("startup")`:** Still works in FastAPI 0.104+, though newer FastAPI recommends `lifespan` async context managers.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Global state:** `JOBS_DB: Dict[str, Dict]`, `SYSTEM2_JOBS_DB: Dict[str, Dict]`, `CATALOG_DB: Dict[str, Dict]`, `CATALOG_STORE_FILE = CONFIG.storage_root / "active_listings.json"`, `MAIN_EVENT_LOOP`.
- **Static Mounts:** `/storage` → `CONFIG.storage_root`, `/uploads` → `CONFIG.storage_root / "uploads"`.
- **`_run_pipeline_job(job_id, temp_image_path, product_id, force)`:** Mutates `JOBS_DB[job_id]`, cleans up `temp_image_path` inside `finally`, and calls `_maybe_auto_trigger_system2` on `COMPLETED`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### App Setup, Static Mounts & Executors
```python
# Lines 81–120
app = FastAPI(title="BazarSetu V3.0 - Product Image Intelligence API", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

CONFIG.storage_root.mkdir(parents=True, exist_ok=True)
app.mount("/storage", StaticFiles(directory=str(CONFIG.storage_root)), name="storage")
uploads_dir = CONFIG.storage_root / "uploads"
uploads_dir.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")

JOBS_DB: Dict[str, Dict] = {}
SYSTEM2_JOBS_DB: Dict[str, Dict] = {}
CATALOG_DB: Dict[str, Dict] = {}
CATALOG_STORE_FILE = CONFIG.storage_root / "active_listings.json"
...
executor = ThreadPoolExecutor(max_workers=max(2, DEVICE_MGR.device_count * 2))
system2_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="system2-gpu1")
MAIN_EVENT_LOOP: Optional[asyncio.AbstractEventLoop] = None
_LOCK_INIT_GUARD = __import__("threading").Lock()
_SYSTEM2_GPU1_LOCKS: Dict[int, asyncio.Lock] = {}
```
- **Line 89 (`allow_origins=["*"]` + `allow_credentials=True`):** Security misconfiguration in browsers/prod (never ship wildcard origin with credentials!).
- **Line 116:** `system2_executor` has `max_workers=1`, reinforcing the single-threaded GPU 1 guarantee alongside `_get_system2_gpu1_lock()`.

#### Per-Loop Lock, Lazy Singletons & Startup
```python
# Lines 123–207
def _get_system2_gpu1_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    loop_id = id(loop)
    with _LOCK_INIT_GUARD:
        lock = _SYSTEM2_GPU1_LOCKS.get(loop_id)
        if lock is None:
            lock = asyncio.Lock()
            _SYSTEM2_GPU1_LOCKS[loop_id] = lock
        return lock

def get_system3_engine() -> System3VoiceEngine:
    global system3_engine
    if system3_engine is None:
        extractor = Gemma4VoiceExtractor(system2_engine=system2_engine)
        system3_engine = System3VoiceEngine(storage_root=CONFIG.storage_root, extractor=extractor)
    return system3_engine

@app.on_event("startup")
async def startup_event():
    global MAIN_EVENT_LOOP
    MAIN_EVENT_LOOP = asyncio.get_running_loop()
    get_pipeline_engine()
    _load_catalog_store()
    if os.getenv("SYSTEM2_PRELOAD", "0") == "1":
        get_system2_engine().load()
        get_taxonomy_grounder().precompute_text_priors()
```
- **Line 167:** **Subtle stale-reference bug!** Passes the *current* module variable `system2_engine` instead of calling `get_system2_engine()`—if Voice runs before System 2 ever initializes, `Gemma4VoiceExtractor` is stuck with `system2_engine=None` forever!
- **Line 201:** Captures `MAIN_EVENT_LOOP` so synchronous worker threads (`_run_pipeline_job`) can safely schedule System 2 coroutines via `asyncio.run_coroutine_threadsafe(..., MAIN_EVENT_LOOP)` later!

#### Background Worker (`_run_pipeline_job`)
```python
# Lines 209–289
def _run_pipeline_job(job_id: str, temp_image_path: Path, product_id: str, force: bool):
    engine = get_pipeline_engine()
    try:
        JOBS_DB[job_id]["status"] = JobStatus.PROCESSING
        res = engine.process_single(temp_image_path, product_id=product_id, force=force)
        JOBS_DB[job_id]["status"] = JobStatus.VALIDATING

        # converts original, marketplace, thumbnail, cutout, mask paths -> "/storage/..." URLs
        final_status = JobStatus.COMPLETED if res.status == "COMPLETED" else JobStatus.ACTION_REQUIRED
        JOBS_DB[job_id].update({
            ...,
            "fidelity": FidelityInfo(delta_e00=res.delta_e00, boundary_f1=res.boundary_f1, mask_iou=0.96, verified=(res.status == "COMPLETED")),
            "latencies": LatencyInfo(gpu_inference_latency_ms=res.gpu_inference_latency_ms, total_processing_latency_ms=res.total_latency_ms),
            "raw_result": res
        })
        if final_status == JobStatus.COMPLETED:
            _maybe_auto_trigger_system2(product_id=product_id, front_path=res.marketplace_image_path or res.cutout_path or res.original_path)
    except Exception as e:
        JOBS_DB[job_id]["status"] = JobStatus.FAILED
        JOBS_DB[job_id]["seller_message"] = f"Internal processing error: {e}"
        JOBS_DB[job_id]["completed_at_iso"] = datetime.now(timezone.utc).isoformat()
    finally:
        if temp_image_path.exists():
            temp_image_path.unlink()
```
- **Line 260:** Again hardcodes `mask_iou=0.96` instead of passing through `res`!
- **Line 267:** Stores full `raw_result` object in memory inside `JOBS_DB` (never evicted → slow memory leak under high upload volume!).
- **Lines 287–289:** Always deletes temporary uploaded image even when exceptions occur.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Async Startup + Job Execution
| Step | Line(s) | Action | State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `199–206` | `startup_event()` | `MAIN_EVENT_LOOP` set, `pipeline_engine` ready, `active_listings.json` loaded | Ready for HTTP requests |
| 2 | `212–218` | `_run_pipeline_job` | `PROCESSING` → `engine.process_single` → `VALIDATING` | Runs off main event loop |
| 3 | `248–276` | Update `JOBS_DB` & trigger S2 | `COMPLETED`, `/storage/...` URLs built, temp file deleted | Auto-queues System 2 if enabled |

#### Failure Path — Exception Inside `engine.process_single`
| Step | Line(s) | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `278–285` | `except Exception as e:` | `JOBS_DB[job_id]["status"] = FAILED` | Client sees error on next poll |
| 2 | `287–289` | `finally:` | `temp_image_path.unlink()` | Zero leaked temp files |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1`–`L5`, `L6.1`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.3`–`L6.6` (remaining parts of `api/server.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *In-memory `JOBS_DB` + `ThreadPoolExecutor` vs Redis + Celery:* Zero external broker needed inside a single Kaggle container; easy to swap behind a repository interface later.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Volatile `JOBS_DB` / `SYSTEM2_JOBS_DB` with unbounded growth:** Server restart loses all job history; never evicts completed jobs (memory leak!).
  2. **`id(loop)` memory reuse trap in `_SYSTEM2_GPU1_LOCKS`:** When an event loop is garbage-collected, Python can reuse its memory address `id()` for a future loop—returning a stale lock bound to the dead loop! Better to use `weakref.WeakKeyDictionary()`.
  3. **Public `/storage` static mount exposes ALL product folders** (including `original/` raw uploads, `audio/` voice clips, and `metadata/*.json`!). Sensitive seller audio should never sit on an unauthenticated static mount.
  4. **Stale `system2_engine` reference in `get_system3_engine()` (line 167)** and **wildcard CORS `["*"]` with `allow_credentials=True` (lines 89–90)**.
  5. **Non-atomic `_save_catalog_store()` (lines 184–189)** and **relative `CATALOG_STORE_FILE` frozen at import time** (changing `CONFIG.storage_root` later doesn't move `CATALOG_STORE_FILE`!).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is keying an `asyncio.Lock` cache by `id(loop)` subtly buggy in Python?"*
     **A:** After a loop closes and is garbage-collected, CPython may allocate a brand-new loop at the exact same memory address `id()`. A `weakref.WeakKeyDictionary()` keyed by the loop object itself automatically drops the entry when the loop dies.
  2. **Q:** *"What security issue exists in mounting `app.mount('/storage', StaticFiles(directory=str(CONFIG.storage_root)))`?"*
     **A:** It makes every file under `storage/` publicly downloadable with zero auth—including raw artisan voice notes (`audio/`), internal JSON metadata (`metadata/`), `active_listings.json`, and `system2_visual_index.json`! Only derived public image assets (`marketplace/`, `thumbnails/`) should be served publicly (or via signed URLs).

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Start `api.server` locally and try `GET /storage/active_listings.json` (with `TestClient`)—confirm an unauthenticated caller can download the entire catalog store!
- **Rebuild-From-Scratch Target:** Replace `_SYSTEM2_GPU1_LOCKS` with `weakref.WeakKeyDictionary()` and mount only public image routes instead of all of `CONFIG.storage_root`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `api/server.py` allocate a separate `system2_executor = ThreadPoolExecutor(max_workers=1)` instead of reusing `executor`?
   <details><summary>Reveal Answer</summary>It isolates GPU 1 `llama.cpp` inference to a single dedicated worker thread so System 2 never blocks System 1/SigLIP/I/O threads and never executes two unsafe concurrent calls against `llama_cpp.Llama`.</details>
2. **Code-Trace:** If a client calls `/api/v1/system3/voice/p1` *before* any System 2 endpoint runs, what is `system3_engine.extractor._system2_engine`?
   <details><summary>Reveal Answer</summary>`None`, because `get_system3_engine()` (line 167) passes the module global `system2_engine` as it stands at initialization time instead of calling `get_system2_engine()`.</details>
3. **Production Failure:** A Kaggle tunnel restarts after 4 hours. What happens to `JOBS_DB`, `SYSTEM2_JOBS_DB`, and `CATALOG_DB`?
   <details><summary>Reveal Answer</summary>`JOBS_DB` and `SYSTEM2_JOBS_DB` vanish completely (in-memory dicts only), while `CATALOG_DB` reloads from `storage/active_listings.json` (and System 2/3/4 outputs remain on disk in `metadata/*.json` without being rehydrated into `SYSTEM2_JOBS_DB`).</details>

---
### v3.1 Surgical Code Sync (`api/server.py`, Lines 1–336)
- **Security & Storage Helpers (`lines 126–206`):** `_check_api_key`, `_resolve_seller_id`, `_save_upload_limited`, `_assert_within_storage_root`, `serve_public_storage_asset`, `block_private_uploads`. Deep line-by-line walkthrough lives in [L_6_6b_api_server_part_f_drafts_pricing_obs.md](L_6_6b_api_server_part_f_drafts_pricing_obs.md).
- **Durable Store & Locks (`lines 231–254`):** `get_durable_store()` lazily opens `CONFIG.storage_root / "bazarsetu.db"`; `_SYSTEM2_GPU1_LOCKS` switched from `Dict[int, Lock]` to `weakref.WeakKeyDictionary`; `_BACKGROUND_TASKS` keeps strong task references.
- **System 3 Lazy Ref Refresh (`lines 285–295`):** `get_system3_engine()` updates `extractor.system2_engine` when `system2_engine` initializes later.
- **Atomic Catalog Persistence (`lines 307–317`):** `_save_catalog_store()` writes temp file + `flush()` + `os.fsync()` + `replace()`.

