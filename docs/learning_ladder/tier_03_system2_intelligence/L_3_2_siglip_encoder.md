# Level 3.2 — Shared SigLIP-Base Feature Encoder (`system2/siglip_encoder.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.2 — Shared SigLIP-Base Feature Encoder (system2/siglip_encoder.py)`
- **Strict Prerequisites:** `L1.1` (`transformers`, `torch`, `numpy`), `L1.3` (CUDA/FP16 fundamentals)
- **Exact Source Scope:** `system2/siglip_encoder.py` (**Lines 1–162**) — `DEFAULT_SIGLIP_MODEL`, `SIGLIP_DIM`, `l2_normalize`, `extract_feature_tensor`, `SigLIPConfig`, and `SigLIPEncoder` (`__init__`, `_resolve_device`, `load`, `encode_image`, `encode_texts`).
- **What You Will Own After This Level:**
  1. Explain why one shared `SigLIP-base-patch16-384` backbone on **`cuda:0` (FP16)** powers both **zero-shot taxonomy priors** and **visual duplicate search** without consuming GPU 1.
  2. Trace L2 normalization and why **dot product of unit vectors == cosine similarity**.
  3. Understand the real-world `transformers` compatibility shim (`extract_feature_tensor` & `dtype` vs `torch_dtype` fallback) and thread-safety locking.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Imagine a super-fast art librarian who can turn **any product photo** OR **any short English phrase** (like `"a studio product photo of a hand-hammered copper kalash"`) into a **768-number GPS coordinate** (`float32` vector on a unit sphere).
- Two photos of the same brass diya land at almost the **same GPS spot** (cosine similarity ≈ `0.95` → duplicate listing!).
- A photo of a copper kalash lands closest to the GPS spot of the text `"copper kalash"` (zero-shot Day-1 category hint!).

By loading this lightweight librarian *once* on `cuda:0` alongside BiRefNet, both Step 5 (taxonomy) and Step 6 (duplicate search) share one tiny model (~800 MB FP16) without touching GPU 1's Gemma 4.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **SigLIP (Sigmoid Loss for Language-Image Pre-Training):** An improved CLIP-style dual encoder trained with pairwise sigmoid loss rather than softmax cross-entropy—stronger zero-shot classification & retrieval at compact sizes (`base-patch16-384` outputs `768`-dim embeddings).
- **L2 Normalization & Cosine Similarity:**
  $$\hat{v} = \frac{v}{\|v\|_2}, \quad \text{cos}(a, b) = \hat{a} \cdot \hat{b} \in [-1, 1]$$
  When vectors are L2-normalized *once* at encode time, every downstream similarity search becomes a blazingly fast dot product! Zero-vector guard (`norm > 1e-12`) avoids `NaN` division.
- **Dependency Injection for Offline Testing:** `image_encode_fn` and `text_encode_fn` let unit tests swap out HuggingFace downloads with deterministic dummy NumPy vectors.
- **`transformers` API Drift:** Newer `transformers` versions replaced `torch_dtype=` with `dtype=`, and some `get_image_features` / `get_text_features` calls return `BaseModelOutputWithPooling` instead of a bare `torch.Tensor`.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Env Var:** `SYSTEM2_SIGLIP_MODEL` (default `"google/siglip-base-patch16-384"`).
- `l2_normalize(vec: np.ndarray) -> np.ndarray` — `(D,)` or `(N, D)` `float32`.
- `encode_image(image_source: str | Path | PIL.Image) -> (768,) float32` unit vector.
- `encode_texts(prompts: Sequence[str]) -> (N, 768) float32` row-normalized matrix (`(0, 768)` if empty).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Helpers: `l2_normalize` & `extract_feature_tensor`
```python
# Lines 24–52
DEFAULT_SIGLIP_MODEL = os.getenv("SYSTEM2_SIGLIP_MODEL", "google/siglip-base-patch16-384")
SIGLIP_DIM = 768

def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms

def extract_feature_tensor(out: Any) -> Any:
    if hasattr(out, "detach"):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        val = getattr(out, attr, None)
        if val is not None and hasattr(val, "detach"):
            return val
    last_hidden = getattr(out, "last_hidden_state", None)
    if last_hidden is not None and hasattr(last_hidden, "detach"):
        return last_hidden[:, 0]
    raise TypeError(f"Unsupported SigLIP feature output type: {type(out).__name__}")
```
- **Lines 28–36:** Cleanly handles both 1D image vectors and 2D batches of text prompts without dividing by zero.
- **Lines 39–51:** Duck-typed feature extractor (fixes commit `027c0d1`!): accepts bare tensors (`hasattr(out, "detach")`), pooling outputs (`pooler_output`, `image_embeds`, `text_embeds`), or CLS token fallback (`last_hidden_state[:, 0]`).

#### `SigLIPEncoder` Lifecycle & Double-Checked Locking
```python
# Lines 60–110
class SigLIPEncoder:
    def __init__(self, config=None, lazy_load=True, image_encode_fn=None, text_encode_fn=None):
        self.cfg = config or SigLIPConfig()
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._device = self.cfg.device
        self._image_encode_fn = image_encode_fn
        self._text_encode_fn = text_encode_fn
        if not lazy_load and self._image_encode_fn is None:
            self.load()

    def _resolve_device(self) -> str:
        if self._device:
            return self._device
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        if self._model is not None or self._image_encode_fn is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModel, AutoProcessor
            device = self._resolve_device()
            self._device = device
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            self._processor = AutoProcessor.from_pretrained(self.cfg.model_id)
            try:
                self._model = AutoModel.from_pretrained(self.cfg.model_id, dtype=dtype)
            except TypeError:
                self._model = AutoModel.from_pretrained(self.cfg.model_id, torch_dtype=dtype)
            self._model.to(device)
            self._model.eval()
```
- **Lines 89–93:** Classic **double-checked locking**—fast unlocked read when already loaded, thread-safe locked re-check on cold start so two concurrent requests don't download SigLIP twice!
- **Lines 103–106:** Handles `transformers` v5 `dtype=` vs v4 `torch_dtype=` cleanly!
- **Lines 97 & 107:** FP16 on CUDA (`cuda:0`), FP32 on CPU (CPU FP16 ops are slow/unsupported).

#### `encode_image` & `encode_texts`
```python
# Lines 111–162
    def encode_image(self, image_source):
        if self._image_encode_fn is not None:
            return l2_normalize(np.asarray(self._image_encode_fn(image_source), dtype=np.float32))
        if self._model is None:
            self.load()
        # convert path or PIL.Image to RGB
        ...
        with self._lock:
            inputs = self._processor(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            if str(self._device).startswith("cuda") and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
            with torch.inference_mode():
                features = self._model.get_image_features(**inputs)
            tensor = extract_feature_tensor(features)
            vec = tensor.detach().float().cpu().numpy()[0]
        return l2_normalize(vec)

    def encode_texts(self, prompts):
        if not prompts:
            return np.zeros((0, self.cfg.embedding_dim), dtype=np.float32)
        if self._text_encode_fn is not None:
            return l2_normalize(np.asarray(self._text_encode_fn(prompts), dtype=np.float32))
        if self._model is None:
            self.load()
        with self._lock:
            inputs = self._processor(text=list(prompts), padding="max_length", truncation=True, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.inference_mode():
                features = self._model.get_text_features(**inputs)
            tensor = extract_feature_tensor(features)
            mat = tensor.detach().float().cpu().numpy()
        return l2_normalize(mat)
```
- **Lines 133–134:** Explicitly casts `pixel_values` to `float16` on CUDA (because `AutoProcessor` outputs `float32` tensors!).
- **Line 138:** Casts back `.float()` on GPU *before* `.cpu().numpy()`—guarantees FP32 precision for L2 normalization and cosine dot products!
- **Line 156:** `padding="max_length"` matches SigLIP's pretrained training recipe (unlike CLIP, SigLIP was trained with fixed `max_length=64` padding—critical for accurate zero-shot scores!).

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Encoding a Studio Kalash Image on `cuda:0`
| Step | Line(s) | Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `116, 89` | `encode_image("kalash.webp")` | Lazy-loads SigLIP on `cuda:0` FP16 | First request pays load cost once |
| 2 | `127` | `Image.open(...).convert("RGB")` | `PIL.Image` RGB | Ensures 3 channels (strips PNG alpha) |
| 3 | `133–136` | Processor + `.to(fp16)` + `get_image_features` | `(1, 768)` FP16 tensor | Forward pass inside `inference_mode()` |
| 4 | `138–139` | `.float().cpu().numpy()[0]` → `l2_normalize` | `(768,) float32`, `norm == 1.0` | Ready for dot-product similarity |

#### Edge / Failure Path — `lazy_load=False` With Only `text_encode_fn` OR Corrupt Return Type
| Step | Line(s) | Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `143–144` | `encode_texts([])` | `np.zeros((0, 768), float32)` | Avoids processor crash on empty batch |
| 2 | `52` | `extract_feature_tensor("bad")` | Raises `TypeError: Unsupported SigLIP feature output type: str` | Fail-loud compatibility guard |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1`, `L1.3` (PyTorch/CUDA concepts — zero internal imports).
- **Who Uses This Brick Next (Forward Pointer Only):** `L3.6`–`L3.7` (`visual_search.py`), `L3.8`–`L3.9` (`taxonomy_grounder.py`), `L6.2` & `L6.5` (`api/server.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Single shared SigLIP on `cuda:0` vs separate taxonomy classifier + image hash (pHash):* pHash breaks under minor lighting/crop changes; SigLIP gives semantic similarity AND Day-1 zero-shot category priors using one ~800 MB model.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Single `self._lock` serializes processor + GPU inference:** CPU PIL decoding is outside the lock (good), yet `encode_texts` and `encode_image` share the lock; fine for low QPS, limits batch throughput under load.
  2. **Unused `List` import** (line 17).
  3. **No `local_target` / pinned revision:** Downloads `google/siglip-base-patch16-384` dynamically from HuggingFace Hub if not cached.
  4. **Transparent PNG edge case:** `opened.convert("RGB")` drops alpha channel directly—if a transparent cutout (`RGBA`) has black RGB under transparent background, corners turn black instead of white! (Passing Stage G `marketplace.webp` avoids this.)
  5. **Notice `encode_texts` does NOT check `self._text_encode_fn is None` in `load()`:** Wait—lines 78 and 89 only check `self._image_encode_fn`, so a test passing *only* `text_encode_fn` with `lazy_load=False` would still trigger HuggingFace download!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why does `encode_texts` pass `padding='max_length'` for SigLIP?"*
     **A:** SigLIP checkpoints were trained with fixed-length padding (typically 64 tokens) and absolute position embeddings without dynamic attention masking over variable lengths; omitting `padding="max_length"` noticeably degrades zero-shot image-text cosine alignment.
  2. **Q:** *"Why cast `tensor.detach().float().cpu().numpy()` before `l2_normalize` instead of normalizing in FP16?"*
     **A:** FP16 has only ~3.3 decimal digits of precision and overflows at `65504`; squaring components in `linalg.norm` can overflow/underflow or lose precision, skewing cosine thresholds like `0.88`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Pass a zero vector `np.zeros(768)` and a 2D matrix `np.array([[0, 0], [3, 4]])` into `l2_normalize()`—verify no `NaN` appears and row 1 becomes `[0.6, 0.8]`.
- **Rebuild-From-Scratch Target:** Rewrite `SigLIPEncoder.encode_image` supporting proper RGBA→white-background alpha compositing before `convert("RGB")` so raw `cutouts/*.png` images never get black borders!

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why are embeddings L2-normalized inside `SigLIPEncoder` instead of inside every caller?
   <details><summary>Reveal Answer</summary>It guarantees the invariant once at the source so every downstream caller (`taxonomy_grounder.py` and `visual_search.py`) can compute exact cosine similarity with a single fast dot product (`np.dot`).</details>
2. **Code-Trace:** What happens if you run `SigLIPEncoder(lazy_load=False, text_encode_fn=my_fn)` with `image_encode_fn=None`?
   <details><summary>Reveal Answer</summary>Line 78 checks only `self._image_encode_fn is None`, so it calls `self.load()` and tries to download SigLIP from HuggingFace anyway!</details>
3. **Production Failure:** Two FastAPI worker threads simultaneously call `encode_image()` right after server startup when `self._model is None`. Why won't SigLIP load twice?
   <details><summary>Reveal Answer</summary>Double-checked locking inside `load()` (lines 89–93): the first thread acquires `self._lock` and loads `self._model`; the second waits on the lock, re-checks `if self._model is not None: return`, and reuses the loaded model.</details>

