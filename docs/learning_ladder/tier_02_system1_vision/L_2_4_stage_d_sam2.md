# Level 2.4 — Stage D Fallback: Interactive SAM 2 Tap Refinement (`pipeline/stage_d_sam2.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 2.4 — Stage D Fallback: Interactive SAM 2 Tap Refinement`
- **Strict Prerequisites:** `L1.2` (`CONFIG.models`), `L1.3` (`DEVICE_MGR`)
- **Exact Source Scope:** `pipeline/stage_d_sam2.py` (**Lines 1–109**) — `RefinementResult`, `SAM2InteractiveRefiner` (`__init__`, `_init_predictor`, `refine_tap`).
- **What You Will Own After This Level:**
  1. Explain how normalized `(x, y) ∈ [0, 1]` tap coordinates decouple mobile UI screen resolution from original image pixel dimensions.
  2. Trace SAM 2's promptable point segmentation (`point_coords`, `point_labels`, `multimask_output=False`) and the heuristic circle-brush fallback.
  3. Spot the **real performance and UX flaws** in `refine_tap()` (calling `set_image()` on every tap, binary heuristic erasing soft alpha edges, single-point state loss).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Sometimes even a great automated cutout misses a tiny hollow brass handle or keeps a bit of background inside a necklace loop. Instead of making an artisan learn Photoshop, the Flutter app lets them **tap once on the screen**:
- *"Keep this part"* (`is_foreground=True`) → positive point label `1`.
- *"Erase this part"* (`is_foreground=False`) → negative point label `0`.

`SAM2InteractiveRefiner` converts that phone-screen tap percentage (e.g., halfway across = `0.5`, 30% down = `0.3`) into exact pixel coordinates on the full-resolution original image and runs **Meta's SAM 2** to snap the mask around that object region.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Normalized Coordinates (`[0.0, 1.0]`):** Mobile apps render images scaled down to phone screens (e.g., `390×520 px`). Sending normalized `(norm_x, norm_y)` lets the backend multiply by the true original `(w, h)` (e.g., `3000×4000 px`), staying independent of screen DPI or zoom.
- **Clamping (`np.clip(x, 0, w - 1)`):** Prevents an off-by-one `IndexError` when `norm_x == 1.0` (`1.0 * w == w`, which is 1 pixel outside `[0, w-1]`).
- **SAM 2 Image Encoder vs Prompt Decoder:** SAM 2 splits inference into:
  1. Heavy **image embedding** (`predictor.set_image(rgb)`) — slow (~100–400 ms), needs to run *once per image*.
  2. Lightweight **mask decoder** (`predictor.predict(point_coords, point_labels)`) — fast (~5–15 ms per tap!).
- **`multimask_output=False`:** Tells SAM 2 to return a single best mask instead of 3 ambiguous ambiguity-level masks (part / whole / subpart).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `SAM2InteractiveRefiner(device=None, weights_path=None)`
- `refine_tap(image_bgr, current_mask, norm_x, norm_y, is_foreground=True) -> RefinementResult`
  - `image_bgr`: `(H, W, 3) uint8` (original photo)
  - `current_mask`: `(H, W) uint8` (`0–255`)
  - `norm_x, norm_y`: `float` in `[0.0, 1.0]`
  - `is_foreground`: `bool` (`True` → keep label `1`, `False` → remove label `0`)
  - Output `RefinementResult`: `refined_mask (H, W) uint8`, `refined_cutout (H, W, 4) uint8`, `latency_ms: float`, `method_used: "SAM2_FP16" | "HEURISTIC_TAP_REFINEMENT"`

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Initialization & Lazy Optional Import of `sam2`
```python
# Lines 21–49
@dataclass
class RefinementResult:
    refined_mask: np.ndarray       # uint8 0-255 mask
    refined_cutout: np.ndarray     # 4-channel BGRA
    latency_ms: float
    method_used: str

class SAM2InteractiveRefiner:
    def __init__(self, device: Optional[torch.device] = None, weights_path: Optional[Path] = None):
        self.device = device or DEVICE_MGR.get_device(0)
        self.weights_path = Path(weights_path or CONFIG.models.sam2_weights_path)
        self.predictor = None
        self._init_predictor()

    def _init_predictor(self):
        if self.weights_path.exists() and DEVICE_MGR.has_cuda:
            try:
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
                
                logger.info(f"Loading SAM 2 from {self.weights_path} onto {self.device}...")
                model = build_sam2(CONFIG.models.sam2_config_name, str(self.weights_path), device=self.device)
                self.predictor = SAM2ImagePredictor(model)
                logger.info("SAM 2 Interactive Predictor ready.")
            except Exception as e:
                logger.warning(f"Could not load SAM 2: {e}. Fallback interactive mode active.")
                self.predictor = None
        else:
            self.predictor = None
```
- **Lines 38–39:** Imports `sam2` *inside* `_init_predictor()` so machines without Meta's `sam2` package can still import and run the rest of System 1!
- **Lines 36, 45–49:** Requires *both* local checkpoint existence and CUDA; any missing package/weight/OOM silently degrades `self.predictor = None`.

#### `refine_tap()` — SAM 2 Path vs Circle-Brush Heuristic Fallback
```python
# Lines 51–109
    def refine_tap(
        self,
        image_bgr: np.ndarray,
        current_mask: np.ndarray,
        norm_x: float,
        norm_y: float,
        is_foreground: bool = True
    ) -> RefinementResult:
        h, w = image_bgr.shape[:2]
        px = int(np.clip(norm_x * w, 0, w - 1))
        py = int(np.clip(norm_y * h, 0, h - 1))
        start_time = time.perf_counter()

        if self.predictor is not None and DEVICE_MGR.has_cuda:
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            self.predictor.set_image(image_rgb)
            
            point_coords = np.array([[px, py]], dtype=np.float32)
            point_labels = np.array([1 if is_foreground else 0], dtype=np.int32)
            
            masks, scores, _ = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=False
            )
            refined_mask = (masks[0] * 255).astype(np.uint8)
            method = "SAM2_FP16"
        else:
            # Algorithmic interactive fallback: local region growing / floodFill on gradient
            refined_mask = current_mask.copy()
            radius = int(max(w, h) * 0.04) # 4% of dimension
            cv2.circle(
                refined_mask,
                (px, py),
                radius,
                255 if is_foreground else 0,
                thickness=-1
            )
            # Smooth transition
            refined_mask = cv2.GaussianBlur(refined_mask, (5, 5), 0)
            refined_mask = np.where(refined_mask > 127, 255, 0).astype(np.uint8)
            method = "HEURISTIC_TAP_REFINEMENT"

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        b, g, r = cv2.split(image_bgr)
        refined_cutout = cv2.merge([b, g, r, refined_mask])

        return RefinementResult(
            refined_mask=refined_mask,
            refined_cutout=refined_cutout,
            latency_ms=latency_ms,
            method_used=method
        )
```
- **Lines 63–64:** Converts normalized `[0, 1]` coordinates into safe integer pixel `(px, py)` clamped inside `[0, w-1] × [0, h-1]`.
- **Lines 67–80 (SAM 2 path):** Converts BGR→RGB, runs `set_image()`, predicts 1 mask from 1 point `(1, 2) float32` + label `(1,) int32`, and scales boolean/float mask to `0–255 uint8`.
- **Lines 81–94 (Fallback path):** Comment claims "region growing / floodFill on gradient", but actual code **paints a filled circle** of radius `4% * max(w, h)` (`255` or `0`), blurs `5×5`, and hard-thresholds at `> 127`!
- **Lines 96–108:** Measures elapsed wall time in ms and builds fresh 4-channel BGRA cutout.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Seller Taps Missing Brass Handle (`1000×1000`, `SAM 2` loaded)
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `63–64` | `norm_x=0.8, norm_y=0.5` | `px=800, py=500` | Scaled to pixel space |
| 2 | `68–69` | `predictor.set_image(rgb)` | Image embedding computed on GPU | Encodes full photo |
| 3 | `71–78` | `predict([[800, 500]], [1])` | `masks[0]` shape `(1000, 1000)` | Positive foreground prompt |
| 4 | `79–80` | Scale & tag | `refined_mask` `uint8`, `method="SAM2_FP16"` | Ready for BGRA merge |

#### Failure / Edge Path — Boundary Tap & Fallback Mode (No SAM 2 Weights)
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `63–64` | `norm_x=1.0, norm_y=0.0` | `px=999, py=0` | `np.clip` prevents `px=1000` overflow |
| 2 | `84–93` | Fallback with `is_foreground=False` | Paints black circle `radius=40 px` at `(999, 0)`, then **hard-binarizes entire mask** (`> 127`) | Destroys soft BiRefNet alpha hair/thread edges across the whole image! |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`CONFIG.models`), `L1.3` (`DEVICE_MGR`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.8` (`orchestrator.py`), `L6.3` (`api/server.py` `/v1/jobs/{job_id}/refine`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Single-tap SAM 2 refinement vs asking seller to draw a bounding box/lasso:* Rural smartphone UX favors 1-tap fixes over precise finger dragging.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Doesn't cache `set_image()` embedding:** Every tap re-encodes the entire photo! Caching by `asset_id` makes subsequent taps ~20× faster.
  2. **Ignores `current_mask` in SAM 2 mode:** Passes only a single `(px, py)` point with `mask_input=None` and `is_foreground`—so tapping to *remove* one spot (`is_foreground=False`) asks SAM 2 "segment everything except this point" with zero memory of the existing BiRefNet mask! *(This matches why multi-point refinement was briefly explored in git history `218e223` and reverted in `88c14ad`.)*
  3. **Comment-vs-code mismatch (line 82):** Says "region growing / floodFill on gradient", actually draws a dumb `cv2.circle`.
  4. **Destroys soft alpha matte in fallback (line 93):** `np.where(refined_mask > 127, 255, 0)` turns the *entire* image's feathered BiRefNet matte into jagged binary steps.
  5. **No `autocast(float16)` in SAM 2 path:** Despite `method = "SAM2_FP16"` (line 80), `build_sam2` and `predict` run in default FP32 unless wrapped in `torch.amp.autocast("cuda", dtype=torch.float16)`.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"How do you architect SAM 2 for sub-50ms multi-tap interactive refinement in a REST API?"*
     **A:** Cache the heavy image encoder embedding per `job_id`/`asset_id` (LRU cache in VRAM/host RAM with TTL) and maintain the accumulated list of `(x, y, label)` taps plus optional low-res `mask_input` logits. Each tap only runs the lightweight mask decoder (~10 ms).
  2. **Q:** *"Why is a negative-only point prompt (`label=0`) without `current_mask` broken on `SAM2ImagePredictor.predict()`?"*
     **A:** SAM 2 treats point prompts from scratch unless given `mask_input` or positive anchor points from the target foreground. A lone negative tap gives no positive target definition, producing erratic masks.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `SAM2InteractiveRefiner().refine_tap(img, soft_gradient_mask, 0.5, 0.5, is_foreground=True)` on a machine without SAM 2 weights. Inspect unique values in `refined_mask` (`np.unique`)—notice all smooth gray edge values (`1..254`) vanished and became `{0, 255}`!
- **Rebuild-From-Scratch Target:** Rewrite `refine_tap()` to accept a list of `(norm_x, norm_y, is_fg)` points and pass a local edge-aware `cv2.grabCut` refinement (or feathered circle blend that preserves soft alpha outside the tap radius) in the fallback path.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `refine_tap` accept `norm_x, norm_y` in `[0.0, 1.0]` instead of pixel coordinates?
   <details><summary>Reveal Answer</summary>The Flutter app displays resized previews on varying phone screen resolutions, while refinement runs on the full-res original in `original/`. Normalized coordinates stay invariant to display scaling.</details>
2. **Code-Trace:** If `image_bgr` is `500×800` (`w=800, h=500`) and `norm_x=0.5, norm_y=1.0`, what is `px, py` and fallback circle `radius`?
   <details><summary>Reveal Answer</summary>`px=400`, `py=499` (clipped to `h - 1`), and `radius = int(max(800, 500) * 0.04) = 32` pixels.</details>
3. **Production Failure:** A seller sees a tiny speck of clutter inside a bangle and taps it with `is_foreground=False` on the live SAM 2 path. Why might the *entire* bangle mask change unpredictably?
   <details><summary>Reveal Answer</summary>Because `refine_tap()` discards `current_mask` in the SAM 2 branch and calls `predict()` with only that single negative point (`[0]`) and no positive points or `mask_input`.</details>

