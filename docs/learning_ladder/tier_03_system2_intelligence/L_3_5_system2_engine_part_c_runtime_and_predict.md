# Level 3.5 — System 2 Engine Part C: Runtime, GPU Isolation & Prediction Loop (`system2/engine.py`, Lines 470–706)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.5 — System 2 Engine Part C: Runtime, GPU Isolation & Predict`
- **Strict Prerequisites:** `L3.3`, `L3.4` (`system2/engine.py` Parts A & B)
- **Exact Source Scope:** `system2/engine.py` (**Lines 470–706**) — `System2Engine` (`__init__`, `_resolve_model_paths`, `ensure_ggml_backends_loaded`, `load`, `log_gpu_isolation`, `build_messages`, `predict`).
- **What You Will Own After This Level:**
  1. Explain the **`ggml_backend_load_all_from_path`** dynamic CUDA backend fix required in `llama-cpp-python >= 0.4` before `llama_supports_gpu_offload()` returns `True`!
  2. Trace how `Gemma4ChatHandler` constructor kwargs are inspected dynamically (`inspect.signature`) to stay compatible across wheel releases.
  3. Trace the full `build_messages()` → locked `create_chat_completion()` → extract → normalize → Pydantic validate → **1-attempt self-repair retry loop**.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Part C is the **engine room on GPU 1 (`cuda:1`)**. It:
1. Locates the 2 GGUF brain files (the 4-bit LLM + the FP16 vision projector) locally or from HuggingFace Hub.
2. Wakes up `llama.cpp`'s CUDA plugin and double-checks GPU offload works (refusing to silently crawl on CPU!).
3. Pins 100% of Gemma 4 onto `cuda:1` (`tensor_split=[0.0, 1.0]`) and logs VRAM usage on both GPUs.
4. Packs 1–4 photos at smart resolutions (`768` square / `960` widescreen / `864` label crop / `384` detail).
5. Protects the non-thread-safe C++ model behind a `threading.Lock()` and retries **once at `temperature=0.0`** if the JSON fails validation.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`ctypes` Dynamic Library Loading (`ggml_backend_load_all_from_path`):** `llama-cpp-python >= 0.4` ships `libggml-cuda.so` as a separate runtime plugin inside `llama_cpp/lib/`. Until Python explicitly calls `ggml_backend_load_all_from_path`, `llama_supports_gpu_offload()` returns **`False`** even on a CUDA build!
- **Runtime Signature Introspection (`inspect.signature(fn).parameters`):** Lets code adapt cleanly when third-party wrappers rename kwargs (`mmproj_path` vs `clip_model_path`) or pass `**kwargs` (`VAR_KEYWORD`).
- **Why `flash_attn=False`:** On Turing GPUs (Tesla T4, SM 7.5), older/certain `llama.cpp` multimodal flash-attention kernels can fail or degrade; explicitly disabling it keeps T4 vision-language inference stable.
- **Retry with `temperature=0.0` + Error Feedback:** If attempt 0 (`temperature=0.1`) produces invalid JSON or fails Pydantic validation, attempt 1 switches to greedy decoding (`temperature=0.0`) and appends the exact validation error message to guide self-correction.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `System2Engine(config=None, lazy_load=False, completion_fn=None)` — `completion_fn` enables instant offline unit tests without loading 8+ GB weights.
- `build_messages(product_id, views: Dict[str, str], escalation_mode=False) -> Tuple[List[Dict], List[str]]`.
- `predict(product_id, views: Dict[str, str], escalation_mode=False) -> Dict[str, Any]` — returns validated `ProductIntelligenceOutput.model_dump(mode="json")`. Raises `RuntimeError` if both attempts fail.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `__init__`, Model Resolution & Dynamic GGML Backend Loader
```python
# Lines 470–526
class System2Engine:
    def __init__(self, config=None, lazy_load=False, completion_fn=None):
        self.cfg = config or System2Config()
        self._lock = threading.Lock()
        self._llm = None
        self._chat_handler = None
        self._completion_fn = completion_fn
        self._tool_def = build_product_intelligence_tool()
        self._base_dir = Path(__file__).resolve().parent.parent
        if not lazy_load and self._completion_fn is None:
            self.load()

    def _resolve_model_paths(self) -> Tuple[str, str]:
        if self.cfg.local_weights_dir:
            wdir = Path(self.cfg.local_weights_dir)
            model_path = wdir / self.cfg.model_filename
            mmproj_path = wdir / self.cfg.mmproj_filename
            if model_path.exists() and mmproj_path.exists():
                return str(model_path), str(mmproj_path)
        from huggingface_hub import hf_hub_download
        model_path = hf_hub_download(repo_id=self.cfg.repo_id, filename=self.cfg.model_filename)
        mmproj_path = hf_hub_download(repo_id=self.cfg.repo_id, filename=self.cfg.mmproj_filename)
        return model_path, mmproj_path

    @staticmethod
    def ensure_ggml_backends_loaded() -> None:
        import ctypes, llama_cpp
        try:
            from llama_cpp._ggml import ggml_backend_load_all_from_path
        except ImportError:
            return
        llama_cpp.llama_backend_init()
        lib_dir = Path(llama_cpp.__file__).resolve().parent / "lib"
        if lib_dir.exists():
            ggml_backend_load_all_from_path(ctypes.c_char_p(str(lib_dir).encode("utf-8")))
```
- **Lines 493–506:** Checks `local_weights_dir` first (requires *both* GGUF + mmproj to exist); otherwise downloads via `hf_hub_download` (cached by HF).
- **Lines 510–525:** Gracefully returns if older `llama-cpp-python` lacks `llama_cpp._ggml`; otherwise initializes backend and loads CUDA plugin `.so` files from `llama_cpp/lib/`.

#### `load()` & `log_gpu_isolation()`
```python
# Lines 527–598
    def load(self) -> None:
        if self._llm is not None or self._completion_fn is not None:
            return
        with self._lock:
            if self._llm is not None:
                return
            import llama_cpp
            from llama_cpp import Llama
            try:
                from llama_cpp.llama_multimodal import Gemma4ChatHandler
            except ImportError:
                from llama_cpp.llama_chat_format import Gemma4ChatHandler

            self.ensure_ggml_backends_loaded()
            if not llama_cpp.llama_supports_gpu_offload():
                raise RuntimeError("llama-cpp-python was compiled WITHOUT CUDA GPU offload! ...")

            model_path, mmproj_path = self._resolve_model_paths()
            handler_sig = inspect.signature(Gemma4ChatHandler.__init__).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in handler_sig.values())
            handler_kwargs = {"verbose": self.cfg.verbose}
            if "mmproj_path" in handler_sig or has_varkw:
                handler_kwargs["mmproj_path"] = mmproj_path
            elif "clip_model_path" in handler_sig:
                handler_kwargs["clip_model_path"] = mmproj_path
            # also sets enable_thinking, flash_attn=False, use_gpu=True if accepted
            self._chat_handler = Gemma4ChatHandler(**handler_kwargs)

            llama_kwargs = {
                "model_path": model_path, "chat_handler": self._chat_handler,
                "n_ctx": self.cfg.n_ctx, "n_batch": self.cfg.n_batch,
                "n_threads": self.cfg.n_threads, "n_gpu_layers": self.cfg.n_gpu_layers,
                "main_gpu": self.cfg.main_gpu, "tensor_split": self.cfg.tensor_split,
                "verbose": self.cfg.verbose,
            }
            self._llm = Llama(**llama_kwargs)
            self.log_gpu_isolation()
```
- **Lines 534–543:** Double-checked lock + fails loud if CUDA offload isn't compiled (prevents mysterious 120s-per-image CPU hangs!).
- **Lines 547–563:** Handles `Gemma4ChatHandler` API drift between `llama-cpp-python` forks (`mmproj_path` vs `clip_model_path`, `llama_multimodal` vs `llama_chat_format`).
- **Lines 587–598 (`log_gpu_isolation`):** Uses `torch.cuda.mem_get_info(idx)` to print exact GB used/total on *both* `cuda:0` and `cuda:1` right after loading!

#### `build_messages()` & `predict()`
```python
# Lines 600–706
    def build_messages(self, product_id: str, views: Dict[str, str], escalation_mode: bool = False):
        content_parts = []
        views_used = []
        ordered_keys = [k for k in VIEW_ORDER if k in views] + [k for k in views if k not in VIEW_ORDER]
        for vkey in ordered_keys:
            raw_path = Path(views[vkey])
            resolved_path = raw_path if raw_path.is_absolute() else (self._base_dir / raw_path)
            if escalation_mode or vkey in ("escalation_crop_view", "back_or_label_view"):
                max_dim = self.cfg.escalation_max_dim
            elif vkey == "front_view":
                max_dim = self.cfg.front_max_dim
                if resolved_path.exists():
                    with Image.open(resolved_path) as im:
                        w, h = im.size
                    if min(w, h) > 0 and (max(w, h) / float(min(w, h))) >= 1.45:
                        max_dim = self.cfg.wide_front_max_dim
            else:
                max_dim = self.cfg.secondary_max_dim
            data_uri = prepare_view_data_uri(resolved_path, max_dim=max_dim)
            content_parts.append({"type": "text", "text": f"[VIEW: {vkey}]"})
            content_parts.append({"type": "image_url", "image_url": {"url": data_uri}})
            views_used.append(vkey)
        if not views_used:
            raise ValueError(f"No views provided for product_id={product_id}")
        ...
        return messages, views_used

    def predict(self, product_id: str, views: Dict[str, str], escalation_mode: bool = False) -> Dict[str, Any]:
        if self._llm is None and self._completion_fn is None:
            self.load()
        messages, views_used = self.build_messages(product_id, views, escalation_mode=escalation_mode)
        last_err = None
        for attempt in range(2):
            attempt_messages = messages if attempt == 0 else messages + [{"role": "user", "content": f"Previous JSON failed ({last_err}). Reply with ONLY one valid single-line JSON object matching all keys."}]
            with self._lock:
                fn = self._completion_fn or self._llm.create_chat_completion
                kwargs = {"messages": attempt_messages, "temperature": 0.0 if attempt == 1 else self.cfg.temperature, "max_tokens": 768 if self.cfg.use_tools else self.cfg.max_tokens}
                if self.cfg.use_tools:
                    kwargs["tools"] = [self._tool_def]
                    kwargs["tool_choice"] = {"type": "function", "function": {"name": "submit_product_intelligence"}}
                sig = inspect.signature(fn).parameters
                if "chat_template_kwargs" in sig:
                    kwargs["chat_template_kwargs"] = {"enable_thinking": self.cfg.enable_thinking}
                response = fn(**kwargs)
            try:
                payload = extract_tool_or_json_payload(response)
                normalized = normalize_wire_payload(payload, product_id=product_id, views_used=views_used)
                validated = ProductIntelligenceOutput.model_validate(normalized)
                return validated.model_dump(mode="json")
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"System2Engine failed for {product_id} after 2 attempts: {last_err}")
```
- **Lines 613–626:** Smart dynamic resolution budget! Widescreen images (aspect ratio `>= 1.45:1`, e.g., side-by-side certification seal cards) automatically bump `front_view` from `768 px` → `960 px`. Relative paths resolve against `V3.0/` (`self._base_dir`).
- **Lines 664–705:** Locks inference with `self._lock`, injects `chat_template_kwargs={"enable_thinking": False}` only if supported by `fn`'s signature, validates output, and retries once with error feedback at `temperature=0.0`.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Multi-View Woodcraft (`front_view` + `detail_view` + `back_or_label_view`)
| Step | Line(s) | Function / Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `608` | `ordered_keys` | `["front_view", "detail_view", "back_or_label_view"]` | Enforces `VIEW_ORDER` |
| 2 | `613–626` | Resolution budgets | `768` (`960` if wide), `384`, `864` | Spends visual tokens where text/overview matters |
| 3 | `674–691` | Locked `create_chat_completion` | Single-line JSON dict | `max_tokens=380`, `temperature=0.1` |
| 4 | `694–697` | Extract → normalize → validate | Valid `dict` (`model_dump(mode="json")`) | Succeeds on attempt 0 |

#### Failure / Retry Path — Attempt 0 Truncated, Attempt 1 Recovers
| Step | Line(s) | Function / Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `694` | Attempt 0 `extract_tool_or_json_payload` | Raises `JSONDecodeError` | Model hit syntax hiccup |
| 2 | `665–672` | Attempt 1 appends error prompt | `temperature=0.0` | Greedy deterministic self-repair |
| 3 | `697` | Attempt 1 `model_validate` | Returns valid JSON dict | Recovered cleanly |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1` (`ProductIntelligenceOutput`), `L3.3`–`L3.4` (Part A & B helpers).
- **Who Uses This Brick Next (Forward Pointer Only):** `L3.7` (`visual_search.py` escalation), `L4.7` (`system3/extractor.py` `Gemma4VoiceExtractor`), `L6.2` & `L6.5` (`api/server.py`), `L6.11` (Kaggle eval runners).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *`llama-cpp-python` GGUF QAT on GPU 1 vs HuggingFace `transformers` + `bitsandbytes` 4-bit:* `llama.cpp` gives lower VRAM footprint, deterministic KV-cache reuse, and faster T4 Q4 decode without PyTorch CUDA allocator fragmentation against `BiRefNet` / `SigLIP`.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **No `fn` exception handling inside retry loop (line 691):** If `self._llm.create_chat_completion()` throws a transient error, it isn't inside the `try/except` at lines 693–700 (only parsing/validation is!).
  2. **Attempt 1 leaks context budget:** Appending the retry user message without checking `n_ctx=3072` can overflow context on 4-view inputs (`front` + `detail` + `back` + `escalation`).
  3. **Image opened TWICE for `front_view` (lines 619 & 628):** `build_messages` opens `resolved_path` once to check aspect ratio, then `prepare_view_data_uri` opens it again!
  4. **No `max_tokens` headroom when `escalation_mode=True` or multi-view descriptions are longer**, and `predict()` holds `self._lock` only around `fn(**kwargs)`—good, wait: `build_messages` runs *outside* the lock so CPU JPEG encoding doesn't block GPU 1!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why does `load()` call `ggml_backend_load_all_from_path()` before checking `llama_supports_gpu_offload()`?"*
     **A:** Starting with `llama-cpp-python` 0.4.x's modular ggml backend architecture, CUDA/CPU backends compile as dynamically loaded shared libraries under `llama_cpp/lib/`. Checking `llama_supports_gpu_offload()` before loading those plugins falsely reports `False` and aborts startup.
  2. **Q:** *"Why does `predict()` inject `chat_template_kwargs` conditionally via `inspect.signature(fn)`?"*
     **A:** Two reasons: (1) offline mock `completion_fn` callables in unit tests may not accept `chat_template_kwargs`, and (2) different forks/versions of `llama-cpp-python` vary on exposing that parameter.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Instantiate `System2Engine(completion_fn=mock_fn)` where `mock_fn` returns broken JSON on call 1 and valid JSON on call 2; verify `predict()` automatically retries with `temperature=0.0` and succeeds! Then verify `build_messages("p", {})` raises `ValueError`.
- **Rebuild-From-Scratch Target:** Rewrite `predict()` (Lines 651–706) cleanly adding a `max_ctx` guard and avoiding double-opening `front_view` in `build_messages()`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `System2Engine` use `threading.Lock()` *inside* `predict()`, even though FastAPI also wraps calls with an `asyncio.Lock`?
   <details><summary>Reveal Answer</summary>Defense in depth: `llama_cpp.Llama` is C++ stateful and NOT thread-safe. If any Python script, threadpool, or eval runner calls `engine.predict()` directly from multiple threads without FastAPI's async lock, `self._lock` still prevents segfaults/corrupted KV caches.</details>
2. **Code-Trace:** On attempt 1 of the retry loop, what changes in the completion kwargs compared to attempt 0?
   <details><summary>Reveal Answer</summary>An error-feedback user message containing `last_err` is appended to `attempt_messages`, and `temperature` drops to `0.0`.</details>
3. **Production Failure:** A developer runs `eval/run_system2_kaggle_eval.py` on a brand-new `llama-cpp-python` wheel built without CUDA. What happens?
   <details><summary>Reveal Answer</summary>Line 542 (`if not llama_cpp.llama_supports_gpu_offload():`) fails fast with a clear `RuntimeError` instead of silently loading Gemma 4 12B on CPU and timing out.</details>

