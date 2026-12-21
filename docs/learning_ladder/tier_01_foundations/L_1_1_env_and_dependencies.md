# Level 1.1 — Environment, Dependencies, Secrets Contract & `.gitignore`

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 1.1 — Environment, Dependencies, Secrets Contract & .gitignore`
- **Strict Prerequisites:** `None — Absolute Starting Point`
- **Exact Source Scope:**
  - `requirements.txt` (**Lines 1–16**) — all 15 Python package pins
  - `.gitignore` (**Lines 1–27**) — all exclusion rules protecting secrets, weights, and generated storage
  - **Environment Variable Contract** (derived strictly from `os.getenv`, `os.environ.setdefault`, and `_load_env_key` calls across `V3.0` — `.env` itself is never read or committed)
- **What You Will Own After This Level:**
  1. Map every single dependency in `requirements.txt` to the exact BazarSetu subsystem that requires it (and identify the *missing* packages that Kaggle setup installs separately).
  2. Explain every environment variable that tunes runtime behavior across System 2, System 3, and the API server—plus why `.env`, `storage/`, and weights must never enter Git.
  3. Spot real dependency/packaging gaps (`requirements.txt` vs `kaggle/setup_kaggle.sh`) that interviewers love probing in ML deployment discussions.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Imagine opening a craft workshop before making a single brass diya. You need three things written on the workshop wall before anyone touches clay or metal:
1. **The Tool Shopping List (`requirements.txt`)** — which hammers, kilns, and brushes the workshop needs to buy.
2. **The Workshop House Rules (`.gitignore`)** — what stays locked inside the workshop (keys, finished customer orders, heavy raw metal blocks) and never gets photocopied onto the public noticeboard (GitHub).
3. **The Switchboard Labels (`.env` contract)** — the knobs (which API key unlocks speech-to-text, which GPU runs which model, whether auto-analysis turns on).

For **BazarSetu V3.0**, an artisan uploads a cluttered phone photo of a terracotta pot and records a Marathi voice note. Without this foundation, Python can't load PyTorch on Tesla T4 GPUs, OpenCV can't decode smartphone JPEGs, Groq Whisper can't authenticate, and someone could accidentally push private API keys or gigabytes of `.gguf`/`.safetensors` weights to GitHub.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Minimum Version Specifiers (`>=`):** `torch>=2.1.0` means "install 2.1.0 or *any newer* version." It is flexible for notebooks (like Kaggle's preinstalled CUDA images) but non-deterministic across machines—a newer major version can silently change APIs (for example, `transformers` changing `torch_dtype` to `dtype` or returning `BaseModelOutputWithPooling` instead of a bare tensor).
- **`opencv-python-headless` vs `opencv-python`:** Standard OpenCV links against desktop GUI libraries (GTK/Qt/X11) for `cv2.imshow()`. Linux servers and Kaggle containers have no monitor; the `-headless` wheel omits GUI dependencies to keep images smaller and avoid `libGL.so.1` import crashes.
- **Why `.env` Lives Outside Git:** `.env` stores secrets (like `GROQ_API_KEY`) and deployment overrides. Hardcoding keys in `.py` files or committing `.env` permanently leaks credentials in Git history even after a later commit deletes them.
- **Environment Variable Precedence (`os.environ.setdefault` vs `os.getenv`):**
  ```python
  os.environ.setdefault("SYSTEM2_AUTO_TRIGGER", "1")  # only sets if unset
  flag = os.getenv("SYSTEM2_AUTO_TRIGGER", "0") == "1" # reads or falls back to "0"
  ```
  `setdefault` lets an operator explicitly override the variable from the shell (`SYSTEM2_AUTO_TRIGGER=0 python ...`) while providing a sensible launcher default.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
This level defines static installation/configuration contracts rather than executable Python functions:

| Artifact | Consumer | Exact Shape / Effect |
| :--- | :--- | :--- |
| `requirements.txt` (15 lines) | `pip install -r requirements.txt` | Installs Python wheels matching `>=` constraints |
| `.gitignore` (27 lines) | `git add` / `git status` | Prevents untracked secrets, venvs, caches, `storage/`, `weights/`, and model binaries from entering commits |
| Env vars (10 keys) | `api/server.py`, `system2/engine.py`, `system2/siglip_encoder.py`, `system3/asr_provider.py`, `kaggle/start_api_tunnel.py` | Runtime string values parsed into `bool`, `int`, `str`, or `Optional[str]` |

**Complete Environment Variable Contract Discovered in Code:**

| Variable | Read/Set In | Default | Effect |
| :--- | :--- | :--- | :--- |
| `GROQ_API_KEY` | `system3/asr_provider.py` | `""` (empty) | Bearer token for Groq Whisper (`whisper-large-v3-turbo`); empty raises `ASRUpstreamError` at transcription time |
| `SYSTEM2_AUTO_TRIGGER` | `api/server.py`, `kaggle/start_api_tunnel.py` | `"0"` (`"1"` in tunnel launcher) | Automatically queues System 2 right after System 1 completes |
| `SYSTEM2_PRELOAD` | `api/server.py`, `kaggle/start_api_tunnel.py` | `"0"` (`"1"` in tunnel launcher) | Loads Gemma 4 12B (`cuda:1`) + SigLIP text priors during FastAPI startup |
| `SYSTEM2_MODEL_REPO` | `system2/engine.py` | `"unsloth/gemma-4-12B-it-qat-GGUF"` | HuggingFace repo for quantized Gemma 4 weights |
| `SYSTEM2_MODEL_FILE` | `system2/engine.py` | `"gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"` | GGUF LLM filename |
| `SYSTEM2_MMPROJ_FILE` | `system2/engine.py` | `"mmproj-F16.gguf"` | Multimodal vision projector GGUF filename |
| `SYSTEM2_LOCAL_WEIGHTS_DIR` | `system2/engine.py` | `None` | Optional offline directory containing both GGUF files |
| `SYSTEM2_GPU_ID` | `system2/engine.py` | `"1"` (`int` → `1`) | Pins Gemma 4 `main_gpu` to `cuda:1` |
| `SYSTEM2_N_THREADS` | `system2/engine.py` | `"4"` (`int` → `4`) | CPU thread count passed to `llama_cpp.Llama` |
| `SYSTEM2_SIGLIP_MODEL` | `system2/siglip_encoder.py` | `"google/siglip-base-patch16-384"` | HuggingFace ID for shared GPU 0 SigLIP backbone |

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `requirements.txt` — Deep Learning & Vision Stack
```text
# Lines 1–9
torch>=2.1.0
torchvision>=0.16.0
numpy>=1.24.0
opencv-python-headless>=4.8.0
Pillow>=10.0.0
scipy>=1.11.0
scikit-image>=0.21.0
timm>=0.9.12
einops>=0.7.0
```
- **Lines 1–2 (`torch`, `torchvision`):** Core tensor engine and vision helpers. Runs `BiRefNet-HR`, `SAM 2`, and `SigLIP` in `float16` on Tesla T4 GPUs, and provides CUDA device/event timing APIs.
- **Line 3 (`numpy`):** In-memory array substrate shared across OpenCV (`H×W×3 uint8`), audio PCM samples (`int16`/`int32` → `float64`), and SigLIP 768-d embeddings (`float32`).
- **Lines 4–5 (`opencv-python-headless`, `Pillow`):** OpenCV handles fast C++ image ops (Laplacian blur, Otsu thresholding, GrabCut, bilateral filter, Gaussian blur, WebP encode). Pillow handles header-safe image inspection, RGB conversion, and `LANCZOS` resampling in System 2/eval scripts.
- **Lines 6–7 (`scipy`, `scikit-image`):** `scikit-image` supplies `skimage.color.rgb2lab` and `deltaE_ciede2000` for perceptual color verification ($\Delta E_{00}$). `scipy` supports numerical/scientific utilities relied upon transitively by `scikit-image` and vision models.
- **Lines 8–9 (`timm`, `einops`):** Required by `BiRefNet`'s remote HuggingFace architecture (`trust_remote_code=True`) for vision transformer/backbone layers (`timm`) and tensor axis rearrangements (`einops`).

#### `requirements.txt` — API, Schema & HuggingFace Stack
```text
# Lines 10–15
pydantic>=2.4.0
fastapi>=0.104.0
uvicorn>=0.23.0
python-multipart>=0.0.6
transformers>=4.45.0
huggingface_hub>=0.24.0
```
- **Line 10 (`pydantic>=2.4.0`):** Enforces Pydantic v2 contracts (`model_validate`, `model_dump`, `Field(ge=..., le=...)`) across `api/schemas.py`, `system2/schemas.py`, `system3/schemas.py`, and `system4/schemas.py`.
- **Lines 11–13 (`fastapi`, `uvicorn`, `python-multipart`):** `fastapi` powers the REST API, `uvicorn` is the ASGI server running async event loops, and `python-multipart` is **mandatory** in FastAPI whenever any endpoint accepts `File(...)` / `Form(...)` / `UploadFile` payloads. Without line 13, FastAPI raises `RuntimeError: Form data requires "python-multipart" to be installed` at import time.
- **Lines 14–15 (`transformers`, `huggingface_hub`):** `transformers` loads `BiRefNet` (`AutoModelForImageSegmentation`) and `SigLIP` (`AutoModel`, `AutoProcessor`); `huggingface_hub` downloads GGUF weights (`hf_hub_download`) in `system2/engine.py`.

#### `.gitignore` — Secrets, Environments, Storage & Binaries
```gitignore
# Lines 1–27
# Environment & Secrets
.env

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
.venv/

# Storage & Weights (Large files / Generated outputs)
storage/
weights/
*.pth
*.pt
*.bin
*.safetensors
*.ckpt

# Temporary & Cache
.ipynb_checkpoints/
.pytest_cache/
.DS_Store
```
- **Lines 1–2 (`.env`):** Blocks secret leakage (e.g., `GROQ_API_KEY`, tunnel tokens).
- **Lines 4–12 (Python artifacts):** Excludes bytecode, compiled extensions, and local virtual environments so every developer keeps their own platform-specific binaries out of Git.
- **Lines 14–21 (`storage/`, `weights/`, model extensions):** Prevents generated artisan photos, voice clips, `active_listings.json`, and multi-GB PyTorch/SafeTensors checkpoints from bloating the repo.
- **Lines 23–26 (IDE/Notebook caches):** Keeps Jupyter checkpoints, pytest caches, and macOS metadata clean.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Fresh Local/Kaggle Check
| Step | Line(s) | Action / Expression | Result / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `requirements.txt:1–15` | `pip install -r requirements.txt` | Core vision, Pydantic v2, FastAPI, `multipart`, `transformers` installed | Unpinned `>=` pulls latest compatible wheels |
| 2 | `.gitignore:2` | Developer creates `.env` with `GROQ_API_KEY=...` | `git status` does not list `.env` | Line 2 matches exact filename `.env` |
| 3 | `api/server.py` startup | `os.getenv("SYSTEM2_PRELOAD", "0")` | Evaluates to `"0"` locally; `"1"` when launched via `start_api_tunnel.py` | Avoids crashing a CPU-only laptop by loading 12B Gemma 4 |
| 4 | `system2/engine.py` | `os.getenv("SYSTEM2_GPU_ID", "1")` | `int("1") == 1` | Pins Gemma 4 to `cuda:1` |

#### Edge / Failure Path — Unlisted Package or Missing Secret
| Step | Line(s) | Action / Expression | Result / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `requirements.txt:1–15` | Developer runs `system2/engine.py` `load()` after only `pip install -r requirements.txt` | `ModuleNotFoundError: No module named 'llama_cpp'` | `llama-cpp-python` is NOT in `requirements.txt` (installed separately by `kaggle/setup_kaggle.sh`) |
| 2 | `requirements.txt:1–15` | Developer runs `eval/verify_system2_kaggle_fullstack.py` | `ModuleNotFoundError: No module named 'httpx'` | Test/tunnel deps (`httpx`, `pyngrok`, `sentencepiece`, `protobuf`, `sam2`) are omitted from `requirements.txt` |
| 3 | `.gitignore:15` | Developer commits after running `prepare_system2_golden.py` | `storage/golden/*.png` stays untracked locally | `.gitignore` ignores all of `storage/`, requiring a zip archive restore on Kaggle restarts |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** None (Tier 1 starting point).
- **Who Uses This Brick Next (Forward Pointer Only):** Every subsequent level imports these packages; specifically `L1.2` (`config.py`), `L1.3` (`core/device.py`), `L3.2`/`L3.3` (env vars), `L4.4` (`GROQ_API_KEY`), `L6.2` (`SYSTEM2_*`), and `L6.15` (`kaggle/setup_kaggle.sh`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Flexible `>=` pins vs lockfile (`poetry.lock`/`uv.lock`):* `>=` keeps Kaggle setup fast on pre-baked CUDA containers (avoiding reinstalling a 2GB `torch` wheel), whereas a strict `==` lockfile gives bit-for-bit reproducibility in production containers.
  - *No `llama-cpp-python` in `requirements.txt`:* Building `llama-cpp-python` from source without CUDA flags silently installs a CPU-only wheel. Deferring it to `kaggle/setup_kaggle.sh` lets the script pick a matching CUDA wheel (`cu130`/`cu124`).
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **No `.env.example` committed:** A new engineer cannot discover all 10 env vars without grepping the entire repo.
  2. **Drift between `requirements.txt` and runtime imports:** `llama-cpp-python`, `sentencepiece`, `protobuf`, `httpx` (used in `eval/verify_system2_kaggle_fullstack.py` and FastAPI `TestClient`), `pyngrok`, and `sam2` are missing from `requirements.txt`.
  3. **Missing `*.gguf` in `.gitignore`:** Lines 17–21 ignore `*.pth`, `*.pt`, `*.bin`, `*.safetensors`, `*.ckpt`, but **not** `*.gguf`—a stray GGUF downloaded outside `weights/` or `storage/` could be staged by `git add .`.
  4. **Unpinned upper bounds:** `transformers>=4.45.0` has already caused breaking changes across versions (requiring defensive compatibility code later in `system2/siglip_encoder.py`).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why would you ship `opencv-python-headless` instead of `opencv-python` in a FastAPI ML container?"*
     **A:** Standard `opencv-python` pulls Qt/GTK/X11 shared libraries (`libGL.so.1`, `libgthread`). In minimal Linux containers without a display server, importing `cv2` fails with `ImportError` unless extra OS packages are installed, and image size balloons by tens of megabytes for GUI APIs (`imshow`, `waitKey`) that a headless API never calls.
  2. **Q:** *"Your repo uses `>=` in `requirements.txt` and works on Kaggle today. What breaks six months from now?"*
     **A:** Transitive/major upgrades in `transformers`, `torch`, or `pydantic` can alter return types, deprecate kwargs (like `torch_dtype` → `dtype`), or break remote model code (`trust_remote_code=True`). In production, you separate `requirements.in` (human-editable ranges) from a pinned, hash-checked lockfile (`pip-compile` / `uv.lock`) per environment (CPU CI vs CUDA T4).

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Create a clean temporary venv without `python-multipart` and try importing `api.server`. Observe FastAPI immediately crashing at route registration (`Form`/`File` parameters require `python-multipart`). Also check `git check-ignore -v foo.gguf` vs `git check-ignore -v foo.safetensors` to confirm the `.gitignore` gap.
- **Rebuild-From-Scratch Target:** Write a 15-line `.env.example` documenting every variable in Section 4 (with safe placeholder values) and audit every `import` statement across `V3.0` to list exact split requirements (`requirements-base.txt`, `requirements-eval.txt`, `requirements-gpu.txt`).

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why is `llama-cpp-python` intentionally omitted from `requirements.txt` and installed inside `kaggle/setup_kaggle.sh` instead?
   <details><summary>Reveal Answer</summary>`pip install llama-cpp-python` defaults to a CPU-only build unless given a CUDA wheel URL or `CMAKE_ARGS="-DGGML_CUDA=on"`. `setup_kaggle.sh` probes Python version and `nvcc` CUDA release to fetch a matching prebuilt GPU wheel and asserts `llama_supports_gpu_offload()`.</details>
2. **Code-Trace:** If someone runs `python kaggle/start_api_tunnel.py` while explicitly exporting `SYSTEM2_AUTO_TRIGGER=0` in their shell, what value does `api/server.py` see?
   <details><summary>Reveal Answer</summary>`"0"`. `start_api_tunnel.py` uses `os.environ.setdefault("SYSTEM2_AUTO_TRIGGER", "1")`, which leaves an already-set environment variable untouched.</details>
3. **Production Failure:** A colleague drops `gemma-4-12B-it-qat-UD-Q4_K_XL.gguf` in the repo root and runs `git add -A`. Does `.gitignore` stop it?
   <details><summary>Reveal Answer</summary>No. `.gitignore` lines 17–21 ignore `*.pth`, `*.pt`, `*.bin`, `*.safetensors`, and `*.ckpt`, plus `weights/` and `storage/`, but do not include `*.gguf`.</details>

