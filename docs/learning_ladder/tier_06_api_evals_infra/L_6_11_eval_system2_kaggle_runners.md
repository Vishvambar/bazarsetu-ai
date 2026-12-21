# Level 6.11 — System 2 Kaggle Profiler, Eval Runner & Full-Stack Verifier

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.11 — System 2 Kaggle Profiler, Eval Runner & Full-Stack Verifier`
- **Strict Prerequisites:** `L3.5` (`System2Engine`), `L6.5` (`api/server.py` System 2 routes), `L6.9` (`prepare_system2_golden.py`), `L6.10` (`system2_eval.py`)
- **Exact Source Scope:**
  - `eval/profile_system2_kaggle.py` (**Lines 1–115**) — `COMPACT_PROMPT`, `run_variant`, `main`
  - `eval/run_system2_kaggle_eval.py` (**Lines 1–121**) — CLI runner writing `storage/eval_reports/step4_report.json`
  - `eval/verify_system2_kaggle_fullstack.py` (**Lines 1–146**) — `run_live_check` over live Dual-T4 + `httpx.ASGITransport`
- **What You Will Own After This Level:**
  1. Explain the exact **A/B profiling experiment** (`TEST D1`: no grammar vs `TEST D2`: `response_format={"type": "json_object"}`) that drove `System2Config.use_tools = False`.
  2. Trace how `run_system2_kaggle_eval.py` runs all 43 products, saves audit JSON, and exits `0` / `1` cleanly for automation.
  3. Trace how `verify_system2_kaggle_fullstack.py` tests live VRAM isolation (`cuda:0` SigLIP + `cuda:1` Gemma 4) and concurrent FastAPI requests in-process via `httpx.ASGITransport`!

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Three specialized Kaggle pit-crew scripts validate System 2 on real dual Tesla T4 hardware:
1. **`profile_system2_kaggle.py` (Speed Dyno):** Measures tokens/sec and latency with vs without JSON grammar mode on one test product (`metalware1`).
2. **`run_system2_kaggle_eval.py` (Full Track Exam):** Restores the golden cutout zip, loads Gemma 4 on `cuda:1`, grades all 43 products against `RELEASE_GATES`, saves `step4_report.json`, and prints failures + attribute mismatches.
3. **`verify_system2_kaggle_fullstack.py` (Dress Rehearsal):** Boots BOTH real GPU models (`SigLIP` on `cuda:0` + `Gemma 4` on `cuda:1`), fires two simultaneous `/api/v1/system2/analyze` calls via in-process ASGI HTTP, prints exact VRAM per GPU, and verifies duplicate search!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`httpx.ASGITransport(app=api_server.app)`:** Sends real async HTTP requests straight through FastAPI routing, Pydantic validation, CORS, and event-loop concurrency **without binding a TCP port** or spawning Uvicorn!
- **Tokens/Second Throughput Metric:** `comp_tok / max(dt, 1e-6)` isolates decode speed from prompt prefill length when comparing inference variants.
- **Process Exit Codes (`return 0 if report["all_gates_passed"] else 1`):** Properly signals CI/shell callers with success (`0`) or failure (`1`).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `profile_system2_kaggle.py` → stdout comparison of `TEST D1` vs `TEST D2`.
- `run_system2_kaggle_eval.py` → `--dataset`, `--auto-restore`, `--repo-id`, `--model-file`, `--mmproj-file`, `--report-out`, `--limit`, `--verbose` → saves JSON report, returns `0` or `1`.
- `verify_system2_kaggle_fullstack.py` → runs `live_kalash` (`metalware6_front.png`) + `live_seal_jar` (`seal4_front.png`) concurrently inside `tempfile.TemporaryDirectory()`, asserts duplicate search returns `live_kalash`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

- **`eval/profile_system2_kaggle.py` (Lines 52–115):** Restores golden zip if found, loads `System2Engine`, prepares `metalware1_front.png` data URI once, runs `TEST D1` (`use_json_rf=False`) and `TEST D2` (`response_format={"type": "json_object"}`), validates both via `extract_tool_or_json_payload` → `normalize_wire_payload` → `ProductIntelligenceOutput.model_validate`, prints exact `s | prompt= | comp= (tok/s) | OK/ERR`.
- **`eval/run_system2_kaggle_eval.py` (Lines 30–121):** Clean CLI wrapper allowing `--repo-id` / `--model-file` / `--mmproj-file` overrides for testing newer quantizations without editing `engine.py`! Saves full report to `storage/eval_reports/step4_report.json` and returns `0` only if `all_gates_passed` is `True`.
- **`eval/verify_system2_kaggle_fullstack.py` (Lines 38–146):**
  - Swaps `CONFIG.storage_root` to a temp dir (restored cleanly in `finally`).
  - Loads **both** live models (`SigLIP` on `cuda:0`, `Gemma 4 12B` on `cuda:1`), prints `torch.cuda.mem_get_info(idx)` per GPU!
  - Injects those live singletons into `api_server.*` globals.
  - Runs `asyncio.gather()` posting `live_kalash` (with `translate_home_decor_for_gateway=True`) and `live_seal_jar` simultaneously, polls until both finish (60s deadline), asserts both `completed`, and verifies `/api/v1/system2/search-duplicates` finds `live_kalash`.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Live Dual-T4 Verification
| Step | File / Line | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `verify:57–64` | Load SigLIP (`cuda:0`) + Gemma 4 (`cuda:1`) | Logs VRAM split per GPU | Confirms physical GPU isolation |
| 2 | `verify:81–96` | Concurrent `POST /analyze` × 2 | Both return `202` | Queues behind `gpu1_lock` |
| 3 | `verify:121–133` | `POST /search-duplicates` (`metalware6_front.png`) | `has_duplicates=True`, top=`live_kalash` | Proves end-to-end GPU 0 index works |

#### Edge / Failure Path — Stale Globals After `verify_system2_kaggle_fullstack.py`
| Step | File / Line | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `verify:74–77, 134–135` | Replaces `api_server.*` globals, restores only `CONFIG.storage_root` | `api_server.visual_index` stays pointing at deleted temp dir! | Safe as standalone script, unsafe if imported in a shared test runner |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.5`, `L6.5`, `L6.9`, `L6.10`.
- **Who Uses This Brick Next (Forward Pointer Only):** Manual/Kaggle CLI execution.

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`profile_system2_kaggle.py` defines its own stale `COMPACT_PROMPT` copy** instead of importing `SYSTEM2_PROMPT` from `system2/engine.py`—benchmark drifts from production prompt!
  2. **`profile_system2_kaggle.py` runs only 1 image, 1 iteration, with NO warmup run**—first call (`TEST D1`) pays cold-start CUDA kernel overhead, unfairly biasing speed comparison against `TEST D2`!
  3. **No `assert` verifying `cuda:0` stays free of LLM layers** in `verify_system2_kaggle_fullstack.py` (only prints VRAM visually).
  4. **Missing `restore` of `api_server.*` globals** inside `finally` of `verify_system2_kaggle_fullstack.py`.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is comparing `TEST D1` then `TEST D2` in `profile_system2_kaggle.py` without a warmup pass statistically flawed?"*
     **A:** The first inference pays one-time CUDA/cuDNN kernel compilation and page-fault overhead, making `D1` look artificially slower than `D2`. Always run 1–2 discarded warmup iterations and report median over multiple runs/images (or alternate execution order!).
  2. **Q:** *"Why does `verify_system2_kaggle_fullstack.py` use `httpx.ASGITransport` instead of starting `uvicorn` in a subprocess?"*
     **A:** In-process ASGI testing exercises the full FastAPI stack (routing, validation, locks, executors) with zero port conflicts, deterministic singleton injection, and instant failure stack traces.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Read `eval/profile_system2_kaggle.py` line 104 and trace why `D1` vs `D2` could flip results purely depending on which runs first! Also check `python3 eval/run_system2_kaggle_eval.py --help`.
- **Rebuild-From-Scratch Target:** Add a 1-image discarded warmup pass and `N=5` timed repeats using `SYSTEM2_PROMPT` imported directly from `system2/engine.py`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `run_system2_kaggle_eval.py` return `0 if report["all_gates_passed"] else 1`?
   <details><summary>Reveal Answer</summary>Standard Unix exit codes allow automated scripts or CI pipelines to detect gate failures immediately (`0` = pass, `1` = fail).</details>
2. **Code-Trace:** In `verify_system2_kaggle_fullstack.py`, what happens if `live_kalash` and `live_seal_jar` haven't both finished after 60 seconds?
   <details><summary>Reveal Answer</summary>The polling loop exits when `time.monotonic() >= deadline` (`done` has `< 2` entries), and line 121 searches duplicates before checking all 2 completed—so it may raise `AssertionError` on `has_duplicates` instead of a clean timeout message!</details>
3. **Production Failure:** A team compares `TEST D1` vs `TEST D2` in `profile_system2_kaggle.py` and sees `D1` is 0.8s slower on run 1. Why shouldn't they conclude `D2` is faster?
   <details><summary>Reveal Answer</summary>There is no discarded warmup call before `TEST D1`, so `D1` absorbs cold-start overhead on a single image (`N=1`).</details>

