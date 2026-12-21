# Level 6.12 — Security & System 1 API Integration Tests (`test_product_master_security.py`, `test_api_endpoints.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.12 — Security & System 1 API Integration Tests`
- **Strict Prerequisites:** `L1.4` (`core/product_master.py`), `L6.3`–`L6.4` (System 1 & BPP routes)
- **Exact Source Scope:**
  - `eval/test_product_master_security.py` (**Lines 1–81**) — `ProductMasterSecurityTests` (`unittest`)
  - `eval/test_api_endpoints.py` (**Lines 1–170**) — `create_dummy_image_bytes`, `run_tests` (`TestClient` integration script)
- **What You Will Own After This Level:**
  1. Trace every path-traversal attack vector tested against `safe_path_segment`, `ProductMasterManager`, and `resolve_within_base`.
  2. Trace all 10 HTTP endpoint checks validating System 1 + Flutter BPP compatibility (including `gallery_0` + `x-forwarded-proto: https` vs `raw_gallery_0`).
  3. Spot why `test_api_endpoints.py` **pollutes real `storage/active_listings.json` and `storage/products/test_craft_001/`** (which we actually saw in the repo!).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Two automated safety nets protect the base layers:
- **`test_product_master_security.py`** plays the role of an ethical hacker throwing `../escape`, `foo\bar`, and null bytes (`bad\x00id`) at the vault door inside a disposable temp folder.
- **`test_api_endpoints.py`** plays the role of Amar's Flutter app hitting every health, upload, gallery, publish, approve, and async job route end-to-end.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`tempfile.TemporaryDirectory()` Isolation:** Guarantees tests run in a clean scratch folder and delete everything afterward—never polluting production `storage/`.
- **`Path.is_relative_to()` (Python 3.9+):** Cleaner, safer path containment assertion than string `startswith()`.
- **`fastapi.testclient.TestClient`:** Runs synchronous HTTP requests against the FastAPI ASGI app in-process (requires `httpx` under the hood!).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `python -m unittest eval/test_product_master_security.py` → 3 unit tests, fully isolated.
- `python eval/test_api_endpoints.py` → procedural script (`run_tests()`) sending 10+ HTTP requests via `TestClient(app)`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

- **`eval/test_product_master_security.py` (Lines 15–81):**
  1. `test_safe_path_segment_rejects_traversal_and_separators` — tests `""`, `"."`, `".."`, `"../etc"`, `"foo/bar"`, `r"foo\bar"`, `"bad\x00id"`, plus valid `"prod_123-ABC.v1"`.
  2. `test_manager_blocks_traversal_and_allows_valid_bundle` — verifies `init_bundle`, `store_original` (64-hex SHA-256 + `is_relative_to`), traversal on `asset_id`, and `save_metadata`.
  3. `test_resolve_within_base_blocks_escape` — verifies `("..", "outside")` raises `ValueError`.
- **`eval/test_api_endpoints.py` (Lines 19–170):**
  - `create_dummy_image_bytes()` builds a `300×300` terracotta ellipse JPEG in memory (`io.BytesIO`).
  - Checks: `GET /`, `/health`, `/api/v1/bpp/health` → `POST /api/v1/bpp/studio-image` → `POST /api/v1/bpp/upload-image` (`studio`, `raw`, `gallery_0` with `x-forwarded-proto: https`, `raw_gallery_0`) → `POST /api/v1/bpp/publish` → `GET /listings` & `/listings/test_craft_001` → `POST /approve` (`"Sahi Hai"`) → `POST /v1/products/upload` (`202`) & `GET /v1/jobs/{job_id}`.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — `gallery_0` vs `raw_gallery_0` Regression Check
| Step | Line(s) | Request | Assertion | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `81–94` | `image_type="gallery_0"`, `x-forwarded-proto: https` | `"/marketplace/" in studio_image_url` AND `startswith("https://")` | Guards commit `835ff6d` |
| 2 | `96–106` | `image_type="raw_gallery_0"` | `"/original/" in url` | Keeps raw images untouched |

#### Side-Effect / Gap — Running `test_api_endpoints.py`
| Step | Line(s) | Effect | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `43–153` | Uses real `CONFIG.storage_root` (no temp dir!) | Leaves `storage/products/test_craft_001/`, `test_async_002/`, AND entry in `storage/active_listings.json`! | Literally explains the leftover test records we saw in `storage/`! |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.4`–`L1.5`, `L6.3`–`L6.4`.
- **Who Uses This Brick Next (Forward Pointer Only):** Developer CI / local regression verification.

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`test_api_endpoints.py` mutates real `storage/` and `active_listings.json`:** Zero temp-dir isolation, and uses `def run_tests()` instead of `unittest.TestCase`—so `python -m unittest discover eval/` **completely skips it!**
  2. **`test_product_master_security.py` misses symlink escape and `.env` leading-dot tests** (even though `resolve_within_base` explicitly has symlink-resolution logic on lines 49–51!).
  3. **`test_api_endpoints.py` never polls the async job to `COMPLETED`**, never tests `DELETE`/`unlist`/`refine`, and never tests HTTP `400`/`404`/`422` error paths!
  4. **Missing `with TestClient(app) as client:` context manager** (so `startup_event` doesn't even run in `test_api_endpoints.py`!).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is `with TestClient(app) as client:` better than `client = TestClient(app)` in FastAPI tests?"*
     **A:** Without the `with` context manager, FastAPI does NOT execute `startup`/`shutdown` lifespan events—masking startup bugs (like broken preload logic or DB connection errors).
  2. **Q:** *"What test case is missing from `ProductMasterSecurityTests` to actually verify `os.path.realpath`?"*
     **A:** Creating a real symlink inside `base/` pointing to a directory outside `base/` (e.g., `/tmp/outside`) and asserting `resolve_within_base(base, "symlink_name")` raises `ValueError`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `python3 -m unittest eval/test_product_master_security.py` (passes cleanly in `< 0.1s` with zero side effects!), then inspect `storage/active_listings.json` to see the real leftover `"test_craft_001"` left behind by an earlier run of `test_api_endpoints.py`.
- **Rebuild-From-Scratch Target:** Convert `test_api_endpoints.py` into a `unittest.TestCase` using `tempfile.TemporaryDirectory()` + `with TestClient(app) as client:` + tests for `unlist`, `DELETE`, `404`, and `422`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `eval/test_product_master_security.py` use `tempfile.TemporaryDirectory()` while `eval/test_api_endpoints.py` doesn't?
   <details><summary>Reveal Answer</summary>`test_product_master_security.py` was written properly as isolated unit tests, whereas `test_api_endpoints.py` is an earlier procedural smoke script that writes directly into `V3.0/storage/`.</details>
2. **Code-Trace:** If you run `python3 -m unittest discover -s eval`, does `test_api_endpoints.py` execute?
   <details><summary>Reveal Answer</summary>No—it contains no `unittest.TestCase` subclass (only `def run_tests()` under `if __name__ == "__main__":`).</details>
3. **Production Failure:** Someone breaks `os.path.realpath` inside `resolve_within_base`. Does `test_product_master_security.py` catch it?
   <details><summary>Reveal Answer</summary>No—none of its 3 tests creates a symbolic link escaping `base_dir`.</details>

