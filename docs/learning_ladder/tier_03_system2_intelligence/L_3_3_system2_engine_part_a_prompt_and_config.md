# Level 3.3 — System 2 Engine Part A: Prompt, Config, Patch Alignment & Schema Inliner (`system2/engine.py`, Lines 1–175)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.3 — System 2 Engine Part A: Prompt, Config & Image Prep`
- **Strict Prerequisites:** `L3.1` (`system2/schemas.py` enums & `ProductIntelligenceOutput`)
- **Exact Source Scope:** `system2/engine.py` (**Lines 1–175**) — `PATCH_SIZE`, `VIEW_ORDER`, `SYSTEM2_PROMPT`, `LEGACY_TOOLS_PROMPT`, `System2Config`, `align_dim_to_patch`, `compute_patch_aligned_size`, `prepare_view_data_uri`, `_resolve_json_schema_refs`, `build_product_intelligence_tool`.
- **What You Will Own After This Level:**
  1. Explain **48px visual patch alignment**, why widescreen scenes get `960 px` while square views get `768 px`, and why data URIs encode resized JPEGs in memory.
  2. Understand why **Gemma 4 compact wire JSON (`use_tools=False`)** replaced forced OpenAI tool-calling (`2.1×` speedup on T4!).
  3. Trace recursive JSON Schema `$ref`/`$defs` inlining and nullable `anyOf` flattening.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Before sending a photo to **Gemma 4 12B** (running on GPU 1), Part A acts as the **shipping clerk preparing the exact package**:
- It writes a crisp instruction manual (`SYSTEM2_PROMPT`) packed with BazarSetu's exact craft rules (Tambat copper mathar, Dhokra lost-wax, Warli, Silk Mark/Handloom Mark/GI Tag/FSSAI seals, 3 ambiguity triggers).
- It snaps image dimensions to clean **48×48 pixel tiles** (Gemma 4's visual patch size) so the GPU doesn't waste compute padding awkward sizes.
- It wraps the resized image as a base64 `data:image/jpeg;base64,...` string compatible with `llama.cpp`'s OpenAI chat API.
- It also keeps a legacy `$ref`-inlined tool schema builder (`build_product_intelligence_tool`) ready if structured tool-calling is ever toggled back on.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Vision Patch Alignment (`PATCH_SIZE = 48`):** Vision Transformers slice images into fixed square patches. Aligning `(width, height)` to exact multiples of `48` guarantees zero clipped border patches and predictable visual token budgets (e.g., `768×768` = `16×16 = 256` tiles; `960×528` = `20×11 = 220` tiles—*fewer* pixels yet sharper horizontal text on side-by-side seal cards!).
- **Quantization (`UD-Q4_K_XL` GGUF + `mmproj-F16.gguf`):** A 12B model in FP16 takes ~24 GB (doesn't fit on a 15 GB T4!). 4-bit QAT quantization shrinks the LLM to ~7.5 GB while keeping the vision projector (`mmproj`) in crisp **F16** so tiny certification logos remain legible.
- **Why Disable Tools/GBNF on 262k Vocab:** `llama.cpp` constrained grammar (GBNF) masks invalid tokens across **262,000 vocabulary logits** on CPU at every single generated token! Prompting compact single-line JSON without GBNF runs **~2.1× faster on Tesla T4**.
- **Base64 Data URI:** Encodes JPEG bytes into ASCII text (`data:image/jpeg;base64,/9j/4AA...`) so `llama-cpp-python`'s chat completion API can ingest images without HTTP calls or temp files.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `System2Config` env vars: `SYSTEM2_MODEL_REPO`, `SYSTEM2_MODEL_FILE`, `SYSTEM2_MMPROJ_FILE`, `SYSTEM2_LOCAL_WEIGHTS_DIR`, `SYSTEM2_GPU_ID` (`1`), `SYSTEM2_N_THREADS` (`4`).
- `compute_patch_aligned_size(width, height, max_dim) -> Tuple[int, int]` (each side multiple of `48`, in `[48, max_dim]`).
- `prepare_view_data_uri(image_path, max_dim) -> str` (`"data:image/jpeg;base64,..."`).
- `build_product_intelligence_tool() -> Dict[str, Any]` (OpenAI tool spec with zero `$ref`/`$defs`).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Constants & Prompt Engineering (`SYSTEM2_PROMPT`)
```python
# Lines 35–60
PATCH_SIZE = 48  # Gemma 4 visual patch size (48x48 pixels)
VIEW_ORDER = ("front_view", "detail_view", "back_or_label_view", "escalation_crop_view")

SYSTEM2_PROMPT = """You are BazarSetu's System 2 Visual Catalog Intelligence Core for Indian handicrafts and ONDC retail.
Inspect ALL views carefully and output ONLY ONE single-line compact JSON object in English ...
Exact Enum & Visual Classification Rules:
- domain: "ONDC:RET16" ... | "ONDC:RET12" ... | "ONDC:RET10" ...
- comp: "single_item" | "matched_set" | "multipack" | "product_with_packaging"
- scale: "pocket_wearable" | "handheld" | "tabletop" | "floor_standing" | "draped_fabric"
- color_fam: EXACT one of ["Red","Blue",...,"Multicolor"]
- finish: "matte"|"glossy"|"metallic"|"oxidized_antique"|"raw_natural"|"woven_textile"|"hammered_mathar"|"glazed"
- mat_fam: "Metal"|"Textile"|"Wood"|"Clay_Ceramic"|"Leather"|"Stone"|"Glass"|"Natural_Fiber"|"Paper_Bamboo"
- pat: subset of [...]
- craft: emit ALL applicable visible tags ...
- seals: list EVERY visible certification badge ANYWHERE in the photo ...
- text: ...; legib: ...; crop: ...
- review: set "mat_conf": 0.65 and "review": ["materials[0].material_name"] whenever ANY of these 3 apply: (a) ... (b) ... (c) ...
Example schema (fill values for the actual input image):
{"product":"<name>","title":"<40-70 char EN title>",...}"""
```
- **Line 36:** Canonical ordering ensures the model always receives the overview (`front_view`) first, macro texture (`detail_view`) second, and label/escalation crops last.
- **Lines 38–55:** Notice how **eval-tuned** this prompt is (reflecting commits `c2fee31`, `d7e906b`, `4e6950d`): compact keys (`cat`, `subcat`, `mat_fam`, `legib`, `kw`), explicit cross-card seal instruction (for `tag3` jar + white logo card scenes!), and **3 very narrow ambiguity rules** for `review`! *(See Code Audit—narrow rules risk overfitting to the 5 ambiguous golden samples!)*

#### `System2Config` (GPU 1 Pinning & Budgets)
```python
# Lines 62–81
@dataclass
class System2Config:
    repo_id: str = os.getenv("SYSTEM2_MODEL_REPO", "unsloth/gemma-4-12B-it-qat-GGUF")
    model_filename: str = os.getenv("SYSTEM2_MODEL_FILE", "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf")
    mmproj_filename: str = os.getenv("SYSTEM2_MMPROJ_FILE", "mmproj-F16.gguf")
    local_weights_dir: Optional[str] = os.getenv("SYSTEM2_LOCAL_WEIGHTS_DIR")
    main_gpu: int = int(os.getenv("SYSTEM2_GPU_ID", "1"))
    tensor_split: List[float] = field(default_factory=lambda: [0.0, 1.0])
    n_gpu_layers: int = -1
    n_ctx: int = 3072
    n_batch: int = 1024
    n_threads: int = int(os.getenv("SYSTEM2_N_THREADS", "4"))
    temperature: float = 0.1
    max_tokens: int = 380
    front_max_dim: int = 768
    wide_front_max_dim: int = 960
    secondary_max_dim: int = 384
    escalation_max_dim: int = 864
    enable_thinking: bool = False
    use_tools: bool = False
    verbose: bool = False
```
- **Lines 68–70:** `main_gpu=1`, `tensor_split=[0.0, 1.0]`, `n_gpu_layers=-1` puts **100% of LLM layers strictly onto `cuda:1`** and `0%` onto `cuda:0`.
- **Lines 71–72:** `n_ctx=3072` handles multi-view image tokens + prompt + JSON output within T4 VRAM; `n_batch=1024` speeds up multimodal prompt prefill.
- **Lines 76–79:** Asymmetric resolution budgets: square hero `768`, widescreen seal cards `960`, macro/secondary views `384`, label escalations `864`.
- **Lines 80–81:** Disables chain-of-thought (`enable_thinking=False`) and GBNF tools (`use_tools=False`) for low latency.

#### Patch Alignment & Data URI Encoding
```python
# Lines 84–116
def align_dim_to_patch(dim: int, max_dim: int) -> int:
    clamped = min(dim, max_dim)
    aligned = (clamped // PATCH_SIZE) * PATCH_SIZE
    return max(PATCH_SIZE, aligned)

def compute_patch_aligned_size(width: int, height: int, max_dim: int) -> Tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    scale = min(1.0, max_dim / float(max(width, height)))
    scaled_w = max(PATCH_SIZE, int(round(width * scale)))
    scaled_h = max(PATCH_SIZE, int(round(height * scale)))
    target_w = max(PATCH_SIZE, min(max_dim, int(round(scaled_w / PATCH_SIZE)) * PATCH_SIZE))
    target_h = max(PATCH_SIZE, min(max_dim, int(round(scaled_h / PATCH_SIZE)) * PATCH_SIZE))
    return target_w, target_h

def prepare_view_data_uri(image_path: str | Path, max_dim: int) -> str:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"System 2 view image not found: {path}")
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        target_size = compute_patch_aligned_size(rgb.width, rgb.height, max_dim)
        if rgb.size != target_size:
            rgb = rgb.resize(target_size, Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
```
- **Line 95:** `min(1.0, ...)` ensures small images are **never artificially upscaled**!
- **Lines 98–99:** Rounds *nearest* multiple of `48`, clamped into `[48, max_dim]`.
- **Lines 109–116:** High-quality `LANCZOS` resize → in-memory JPEG (`quality=92`, crisp text, ~4× smaller base64 payload than PNG) → ASCII data URI.

#### Recursive JSON Schema `$ref` Inliner (`_resolve_json_schema_refs`)
```python
# Lines 119–173
def _resolve_json_schema_refs(node: Any, defs: Dict[str, Any]) -> Any:
    if isinstance(node, list):
        return [_resolve_json_schema_refs(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        ref_key = node["$ref"].split("/")[-1]
        target = _resolve_json_schema_refs(defs.get(ref_key, {}), defs)
        merged = dict(target) if isinstance(target, dict) else {}
        for k, v in node.items():
            if k != "$ref":
                merged[k] = _resolve_json_schema_refs(v, defs)
        return merged
    if "anyOf" in node and isinstance(node["anyOf"], list):
        non_null = [opt for opt in node["anyOf"] if not (isinstance(opt, dict) and opt.get("type") == "null")]
        if len(non_null) == 1:
            resolved = _resolve_json_schema_refs(non_null[0], defs)
            if isinstance(resolved, dict):
                merged = dict(resolved)
                for k, v in node.items():
                    if k != "anyOf":
                        merged[k] = _resolve_json_schema_refs(v, defs)
                return merged
    out: Dict[str, Any] = {}
    for k, v in node.items():
        if k in ("$defs", "title", "description", "default"):
            continue
        out[k] = _resolve_json_schema_refs(v, defs)
    return out

def build_product_intelligence_tool() -> Dict[str, Any]:
    raw_schema = ProductIntelligenceOutput.model_json_schema()
    defs = raw_schema.get("$defs", {})
    inlined = _resolve_json_schema_refs(raw_schema, defs)
    inlined.pop("$defs", None)
    return {"type": "function", "function": {"name": "submit_product_intelligence", "description": "...", "parameters": inlined}}
```
- **Why this matters:** Pydantic v2 emits nested models via `"$ref": "#/$defs/ColorSwatch"` and `Optional[str]` via `"anyOf": [{"type": "string"}, {"type": "null"}]`. Gemma 4's tool template skips nested `$ref` definitions unless inlined—and stripping `title`, `description`, `default` shaves hundreds of prompt tokens!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Widescreen Seal Card (`1920×1080`, `max_dim=960`)
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `95` | `scale = min(1.0, 960/1920)` | `0.5` | Downscale by half |
| 2 | `96–97` | `scaled_w, scaled_h` | `960, 540` | Preserves 16:9 ratio |
| 3 | `98–99` | Snap to multiples of `48` | `(960, 528)` (`20×11` tiles) | `540/48 = 11.25 → 11 * 48 = 528` |
| 4 | `112–116` | `prepare_view_data_uri` | `"data:image/jpeg;base64,..."` | Ready for `image_url` message block |

#### Failure / Edge Path — Invalid Dimensions & Tiny Image
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `93–94` | `compute_patch_aligned_size(0, 500, 768)` | Raises `ValueError: Invalid image dimensions: 0x500` | Guards divide-by-zero |
| 2 | `98–99` | `compute_patch_aligned_size(10, 10, 768)` | `(48, 48)` | Minimum 1 patch enforced |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1` (`ProductIntelligenceOutput`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L3.4` (`engine.py` Part B), `L3.5` (`engine.py` Part C), `L3.6`–`L3.7` (`visual_search.py` imports `PATCH_SIZE` & `compute_patch_aligned_size`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Compact prompt JSON vs GBNF tool-calling:* Removing GBNF masking over 262k vocab cut T4 latency roughly in half (~7.5s) at the cost of needing the defensive normalizer in Part B (`L3.4`) and a 1-retry validation loop in Part C (`L3.5`).
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Severe prompt overfitting to the golden eval set (lines 43–54):** Look at the rules—`"glass mango pickle jars"`, `"white tribal stick-figures on flat wooden tray"`, `"off-white/cream folded kurta+dupatta displayed next to brass bangles & bowl props"`, `"paired engraved bowls with copper-tinted rim vs aged brass contrast"`. Those are verbatim descriptions of specific test images in the 43-product eval set! In real-world unseen artisan uploads, those brittle rules won't generalize (classic **test-set leakage via prompt engineering**).
  2. **Unused `align_dim_to_patch` function (lines 84–88):** Defined and never called inside `engine.py`.
  3. **No recursion cycle guard in `_resolve_json_schema_refs`:** Self-referential Pydantic models would cause `RecursionError`.
  4. **Hardcoded `tensor_split=[0.0, 1.0]`** assumes *exactly* 2 GPUs; if `SYSTEM2_GPU_ID=0` on a single-GPU machine, `tensor_split=[0.0, 1.0]` puts 0% on GPU 0!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is the prompt overfitting in `SYSTEM2_PROMPT` a red flag for production ML evaluation?"*
     **A:** Tuning prompt clauses to name exact held-out test scenes (`"kurta+dupatta next to brass bangles"`) turns the benchmark from a generalization measure into a memorized lookup—inflating reported accuracy while failing on unseen ambiguity patterns in production. You should keep a **strictly unseen blind holdout split** that nobody inspects when writing prompts.
  2. **Q:** *"Why can disabling grammar-constrained tool calling (GBNF) actually be the right production call on a T4?"*
     **A:** On large vocabularies (Gemma 4: ~262k tokens), per-token CPU grammar masking becomes a serious decode bottleneck. If the model already obeys compact JSON ~98% of the time, pairing unconstrained generation with fast Pydantic validation + 1 retry yields 2× lower median latency with identical schema reliability.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `python3 -c "from system2.engine import compute_patch_aligned_size; print(compute_patch_aligned_size(1920, 1080, 960), compute_patch_aligned_size(1000, 1000, 768))"` and also verify that `build_product_intelligence_tool()` contains zero `"$ref"` substrings (`assert "$ref" not in str(build_product_intelligence_tool())`).
- **Rebuild-From-Scratch Target:** Rewrite `_resolve_json_schema_refs()` (Lines 119–158) adding a `visited: set[str]` cycle guard, and generalize `SYSTEM2_PROMPT`'s 3 overfitting ambiguity clauses into category-agnostic visual uncertainty rules.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why keep `mmproj-F16.gguf` in FP16 while quantizing the 12B LLM body to `UD-Q4_K_XL`?
   <details><summary>Reveal Answer</summary>The vision projector is tiny compared to the 12B LLM; keeping it in FP16 preserves sharp visual feature quality for small certification seals and engravings while 4-bit LLM quantization fits the model comfortably inside a 15 GB Tesla T4.</details>
2. **Code-Trace:** If `SYSTEM2_GPU_ID=0` is set on a **1-GPU** server without overriding `tensor_split`, what happens in `System2Config`?
   <details><summary>Reveal Answer</summary>`main_gpu` becomes `0`, but `tensor_split` stays hardcoded to `[0.0, 1.0]` (line 69), which asks `llama.cpp` to place 100% of layers on a non-existent second GPU!</details>
3. **Production Failure:** A widescreen `2000×1000` photo containing a jar + side-by-side certification logos arrives. What target pixel size does `prepare_view_data_uri(..., max_dim=960)` send to Gemma 4?
   <details><summary>Reveal Answer</summary>`(960, 480)` — exact `20×10 = 200` patches (48×48 each), preserving the 2:1 ratio with crisp logo readability.</details>

