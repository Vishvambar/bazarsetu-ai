# Level 6.15 — Kaggle Environment Setup & Batch Runner (`kaggle/setup_kaggle.sh`, `kaggle/run_kaggle.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.15 — Kaggle Dual-T4 Setup & Batch Runner`
- **Strict Prerequisites:** `L1.1`, `L2.8` (`System1Pipeline`), `L3.5` (`System2Engine` GGML notes)
- **Exact Source Scope:**
  - `kaggle/setup_kaggle.sh` (**Lines 1–117**) — dependency install, dynamic CUDA wheel picker for `llama-cpp-python`, smoke verification
  - `kaggle/run_kaggle.py` (**Lines 1–90**) — CLI entrypoint for System 1 batch processing + synthetic fallback pot
- **What You Will Own After This Level:**
  1. Trace **how `setup_kaggle.sh` avoids a 20-minute source compile of `llama-cpp-python`** by querying GitHub Releases for exact `(cpXY, linux_x86_64, cuZZZ)` prebuilt wheels!
  2. Understand the `set -e` fail-fast shell discipline and the post-install GPU-offload assertion (`Gemma4ChatHandler` + `llama_supports_gpu_offload()`).
  3. Trace `run_kaggle.py` CLI flags and catch its unused `--interactive_refine` / `--tap_coord` flags!

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Kaggle hands you a brand-new blank Ubuntu box with two Tesla T4 GPUs every session. These two scripts are your **automated pit-crew setup**:
- **`setup_kaggle.sh`:** Checks the GPUs (`nvidia-smi`), installs Python libs, hunts down the exact prebuilt CUDA wheel for `llama-cpp-python` (matching Python `3.10–3.13` and CUDA `12.x/13.x`), and proves Gemma 4 vision + GPU offload actually work before you waste time downloading 8 GB of weights.
- **`run_kaggle.py`:** Runs a batch of photos through System 1 (or draws a quick synthetic terracotta vase if you pass no photos) and prints a neat summary table.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`set -e` in Bash:** Exits immediately on the first non-zero command instead of blindly continuing through broken installs.
- **Python ABI Wheel Tag (`cp313`, `cp312`, ...):** Prebuilt C/C++ wheels (`.whl`) contain compiled `.so` binaries tied to a specific CPython minor version, OS (`linux_x86_64`), and CUDA runtime (`cu130`, `cu124`).
- **GitHub Releases API Fallback Chain:** Probes `[detected_cuda_tag, "cu130", "cu128", "cu126", "cu124"]` against `JamePeng/llama-cpp-python` releases (which ship Gemma 4 multimodal support!), then falls back to `abetlen` `cu124` binary, then source build with `CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75"` (`75` = Turing Tesla T4!).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `bash kaggle/setup_kaggle.sh` — installs packages and prints CUDA/offload verification summary.
- `python kaggle/run_kaggle.py [--input_images ...] [--product_id ...] [--interactive_refine] [--tap_coord X Y] [--force]` — runs `System1Pipeline.process_batch()`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `kaggle/setup_kaggle.sh` (Lines 1–117)
- **Lines 1–15:** `set -e`, `nvidia-smi`, `python3 --version`, `nvcc --version`, upgrades `pip`, installs `einops timm scikit-image opencv-python-headless pydantic fastapi uvicorn python-multipart huggingface_hub transformers sentencepiece protobuf`.
- **Lines 16–87:** First runs a silent Python probe checking if `llama-cpp-python` *already* has `Gemma4ChatHandler` AND `llama_supports_gpu_offload()` (after loading `ggml_backend_load_all_from_path`). If missing/CPU-only, queries GitHub API for matching JamePeng CUDA wheel, falls back to hardcoded `cp313 cu130` URL, else `abetlen cu124` / source build `sm_75`.
- **Lines 89–117:** Loud final verification printing `llama-cpp-python` version, `llama_supports_gpu_offload()`, `Gemma4ChatHandler`, and every CUDA device's VRAM.

#### `kaggle/run_kaggle.py` (Lines 1–90)
- **Lines 26–33:** Parses `--input_images`, `--product_id`, `--interactive_refine`, `--tap_coord`, `--force`.
- **Lines 41–65:** Uses CLI `--input_images`, else `/kaggle/input/bazarsetu-samples/*.jpg[:4]`, else synthesizes an `800×800` terracotta vase with Gaussian noise into `storage/test_inputs/artisan_pottery_sample.png`.
- **Lines 67–88:** Calls `pipeline.process_batch(input_paths, product_id=args.product_id, force=args.force)` and prints per-asset status/latencies/paths + total turnaround seconds.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Fresh Kaggle `T4 x 2` Notebook Setup + Self-Test
| Step | File / Line | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `setup:14` | `pip install ...` | Vision + FastAPI + HF deps ready | Matches `requirements.txt` + `sentencepiece/protobuf` |
| 2 | `setup:34–78` | Probe fails → GitHub API matches wheel | Installs prebuilt CUDA `llama-cpp-python` | Saves ~20 min compile |
| 3 | `setup:90–115` | Verify GPU offload + `Gemma4ChatHandler` | Prints `cuda:0` & `cuda:1` (14.7 GB each) | Fails fast if CPU-only |
| 4 | `run:49–70` | `python kaggle/run_kaggle.py` | Creates synthetic vase, runs System 1 batch | Prints summary table |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1`, `L1.2`, `L1.3`, `L2.8`, `L3.5` (matching `ggml_backend_load_all_from_path` check).
- **Who Uses This Brick Next (Forward Pointer Only):** Notebook setup preceding `L6.16` (`start_api_tunnel.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Dead CLI flags in `run_kaggle.py` (lines 30–31):** `--interactive_refine` and `--tap_coord` are parsed by `argparse` and **never referenced anywhere**!
  2. **Duplicated `ggml_backend_load_all_from_path` snippet** written twice inside `setup_kaggle.sh` (lines 20–33 and lines 92–104).
  3. **Hardcoded GitHub fallback URL (line 75)** dated `20261122` for `cp313`—if deleted or Kaggle switches Python minor versions, relies on GitHub API (which rate-limits anonymous Kaggle IPs to 60 req/hr!).
  4. **Supply-chain risk:** Downloads unhashed wheels straight from a third-party GitHub repo (`JamePeng/llama-cpp-python`) and uses `pip install --upgrade` without upper pins.
  5. **Notice `setup_kaggle.sh` does NOT install `pyngrok` or `httpx` or `sam2`**, and `run_kaggle.py` says `"Dual-T4 worker pool"` (line 67) even though `System1Pipeline()` now defaults to `gpu_ids=[0]`!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why pass `-DCMAKE_CUDA_ARCHITECTURES=75` in the fallback source build command?"*
     **A:** `75` corresponds to Turing Compute Capability 7.5 (Tesla T4). Compiling *only* for `sm_75` instead of all architectures cuts build time drastically and shrinks the resulting `.so` binary.
  2. **Q:** *"Why can querying `api.github.com` unauthenticated inside a shared cloud notebook environment fail intermittently?"*
     **A:** Shared egress NAT IPs quickly exhaust GitHub's anonymous rate limit (60 requests/hour/IP), returning HTTP `403`. Mirroring vetted wheels to a Kaggle Dataset or private artifact registry eliminates both rate limits and supply-chain fragility.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `python3 kaggle/run_kaggle.py --help` and verify `--interactive_refine` is documented yet unused in lines 66–88!
- **Rebuild-From-Scratch Target:** Wire `--interactive_refine` + `--tap_coord` in `run_kaggle.py` to actually call `pipeline.sam2_refiners[0].refine_tap(...)` and log the before/after delta.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `setup_kaggle.sh` run the `ggml_backend_load_all_from_path` probe twice (before install AND after install)?
   <details><summary>Reveal Answer</summary>First probe skips reinstalling if a valid CUDA wheel with `Gemma4ChatHandler` is already present (idempotent setup); second probe fails fast after install if the fetched wheel still lacks CUDA offload.</details>
2. **Code-Trace:** If you pass `--interactive_refine --tap_coord 0.5 0.5` to `kaggle/run_kaggle.py`, what happens?
   <details><summary>Reveal Answer</summary>Nothing—those flags are parsed at lines 30–31 and never read anywhere in `main()`.</details>
3. **Production Failure:** Kaggle rotates its shared NAT IP onto an exhausted GitHub anonymous rate limit during `setup_kaggle.sh`. On Python `3.12`, what happens?
   <details><summary>Reveal Answer</summary>The GitHub API lookup fails silently (`except Exception: pass`), the hardcoded fallback only matches `cp313`, so `WHEEL_URL` is empty and the script falls back to `abetlen cu124` / source build (which may lack `Gemma4ChatHandler`!).</details>

