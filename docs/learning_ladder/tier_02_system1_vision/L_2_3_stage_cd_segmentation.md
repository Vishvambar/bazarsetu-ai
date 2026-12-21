# Level 2.3 — Stages C & D: Aspect-Ratio-Safe Segmentation & Matting (`pipeline/stage_cd_segmentation.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 2.3 — Stages C & D: BiRefNet-HR Segmentation & Alpha Matting`
- **Strict Prerequisites:** `L1.2` (`CONFIG.models`), `L1.3` (`DEVICE_MGR`)
- **Exact Source Scope:** `pipeline/stage_cd_segmentation.py` (`Lines 1–250` — `SegmentationResult`, `letterbox_pad`, `unpad_mask`, `BiRefNetSegmenter`)
- **What You Will Own After This Level:**
  1. Explain **letterbox padding & exact unpadding** so tall sarees and wide trays never get squashed during neural network resizing.
  2. Trace the full PyTorch FP16 GPU inference pipeline (BGR→RGB, HWC→CHW, ImageNet norm, `torch.cuda.Event` timing, `autocast`, `sigmoid`, CPU transfer, BGRA cutout assembly).
  3. Understand the Otsu-initialized **GrabCut fallback** for CPU/offline environments and identify real bugs in `_load_model()` and `unpad_mask()`.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Imagine cutting a tall brass lamp out of a cluttered living-room photo using scissors. A neural network (`BiRefNet-HR`) expects a **square `896 × 896` sheet**. If you stretch a tall lamp sideways to fill the square, it becomes fat and distorted! Instead:
1. **`letterbox_pad`:** Place the lamp photo inside an `896×896` square *without stretching*, filling empty sides with neutral gray bars (`[128, 128, 128]`).
2. **`BiRefNet-HR` (FP16 GPU):** Paint a grayscale transparency map (matte): `255` = product, `0` = clutter, in-between = wispy threads/edges.
3. **`unpad_mask`:** Trim off the gray bars and stretch the matte cleanly back to the photo's original shape.
4. **BGRA Cutout:** Glue the matte onto the original image as the 4th (Alpha) channel—turning the background invisible.

If CUDA or BiRefNet weights aren't present (like on your laptop), it falls back to classic **GrabCut** so the rest of the pipeline can still be tested.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **ImageNet Normalization:** Pretrained vision encoders expect RGB scaled to `[0, 1]`, then `(x - mean) / std` with `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- **Tensor Axis Layout (`HWC` → `BCHW`):** OpenCV/NumPy store `(H, W, C)`. PyTorch convolutions require `(Batch, Channels, H, W)` → `.permute(2, 0, 1).unsqueeze(0)`.
- **Accurate GPU Timing (`torch.cuda.Event`):** Never time GPU forward passes with `time.perf_counter()` alone without synchronizing! `start_event.record()` / `end_event.record()` measure elapsed milliseconds **directly on the GPU hardware clock**.
- **`sigmoid()`:** Converts raw unbounded logits ($-\infty, +\infty$) into foreground probabilities $(0, 1)$, later scaled to `uint8` `0–255`.
- **OpenCV GrabCut:** Graph-cut iterative segmentation initialized with a bounding rectangle (`cv2.GC_INIT_WITH_RECT`). Pixels marked `0` (definite bg) or `2` (probable bg) become `0`; `1`/`3` become `255`.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `letterbox_pad(image_rgb: (H, W, 3) uint8, target_size=(1024, 1024))` → `(padded: (th, tw, 3) uint8, scale: float, pad_left: int, pad_top: int)`.
- `unpad_mask(padded_mask: (th, tw) uint8, orig_shape=(H, W), scale, pad_left, pad_top)` → `(H, W) uint8`.
- `BiRefNetSegmenter.segment(image_bgr: (H, W, 3) uint8)` → `SegmentationResult`:
  - `mask: (H, W) uint8` (`0–255` alpha matte)
  - `cutout: (H, W, 4) uint8` (BGRA)
  - `bounding_box: Tuple[int, int, int, int]` (`x, y, w, h` tight box of non-zero alpha pixels)
  - `inference_time_ms: float` (CUDA event time on GPU, wall time on CPU GrabCut fallback)
  - `model_name: "BiRefNet-HR"`, `model_version: "epoch_244_fp16"`

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `letterbox_pad` & `unpad_mask`
```python
# Lines 33–64
def letterbox_pad(image_rgb: np.ndarray, target_size: Tuple[int, int] = (1024, 1024)) -> Tuple[np.ndarray, float, int, int]:
    """Pads image to target_size preserving original aspect ratio."""
    h, w = image_rgb.shape[:2]
    tw, th = target_size
    scale = min(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))

    resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = tw - nw
    pad_h = th - nh
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    padded = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT, value=[128, 128, 128]
    )
    return padded, scale, pad_left, pad_top

def unpad_mask(padded_mask: np.ndarray, orig_shape: Tuple[int, int], scale: float, pad_left: int, pad_top: int) -> np.ndarray:
    """Reverts letterbox padding and restores mask to original resolution."""
    orig_h, orig_w = orig_shape
    tw, th = padded_mask.shape[1], padded_mask.shape[0]
    
    nw = int(round(orig_w * scale))
    nh = int(round(orig_h * scale))
    
    cropped = padded_mask[pad_top : pad_top + nh, pad_left : pad_left + nw]
    restored = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return restored
```
- **Line 37:** `min(tw / w, th / h)` picks the *limiting* axis so the entire image fits inside `(tw, th)` with zero cropping or distortion.
- **Lines 43–46:** Handles odd leftover pixels cleanly (`pad_right = pad_w - pad_left` guarantees exact output width `tw`).
- **Lines 48–51:** Constant mid-gray padding `[128, 128, 128]` minimizes harsh white/black border edges for the model.
- **Lines 59–63:** Recomputes exact `(nw, nh)`, slices out the real content region, and resizes back to `(orig_w, orig_h)`. Note `tw, th` on line 57 is unused.

#### Initialization & Model Loading (`_load_model`, `_warmup`)
```python
# Lines 66–150
class BiRefNetSegmenter:
    def __init__(self, device: Optional[torch.device] = None, weights_path: Optional[Path] = None):
        self.device = device or DEVICE_MGR.get_device(0)
        self.weights_path = Path(weights_path or CONFIG.models.birefnet_weights_path)
        self.model = None
        self.model_name = "BiRefNet-HR"
        self.model_version = "epoch_244_fp16"
        
        if DEVICE_MGR.has_cuda:
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float16).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float16).view(1, 3, 1, 1)
        else:
            self.mean = None
            self.std = None
        self._load_model()

    def _load_model(self):
        if not DEVICE_MGR.has_cuda:
            logger.info("CUDA not available; using fallback segmentation.")
            self.model = None
            return

        candidates = [
            self.weights_path,
            Path("/kaggle/working/weights/birefnet"),
            Path("/kaggle/input/birefnet"),
            Path(__file__).resolve().parent.parent / "weights" / "birefnet"
        ]

        local_target = None
        for cand in candidates:
            if cand.exists():
                if cand.is_file():
                    local_target = cand
                    break
                elif cand.is_dir() and any(cand.glob("*.safetensors")) or any(cand.glob("*.pth")) or any(cand.glob("*.bin")):
                    local_target = cand
                    break

        repo_or_path = str(local_target) if local_target else "ZhengPeng7/BiRefNet"
        try:
            from transformers import AutoModelForImageSegmentation
            self.model = AutoModelForImageSegmentation.from_pretrained(
                repo_or_path, trust_remote_code=True, torch_dtype=torch.float16
            ).to(self.device)
            self.model.eval()
            self._warmup()
        except Exception as e:
            # tries torch.load(local_target) if local_target is a file, else sets self.model = None
```
- **Lines 79–81:** Pre-allocates `mean`/`std` tensors on GPU once in FP16 with broadcastable shape `(1, 3, 1, 1)`—avoids recreating CPU→GPU tensors on every request.
- **Lines 108:** **Operator precedence bug!** `cand.is_dir() and any(...) or any(...) or any(...)` evaluates as `(cand.is_dir() and any(safetensors)) or any(pth) or any(bin)`—meaning if a *non-dir* wasn't caught by `is_file()`, or weirdly structured path exists, `glob` runs without `is_dir()`. Parentheses were intended around the three `any(...)` checks.
- **Line 112:** Falls back to downloading `"ZhengPeng7/BiRefNet"` from HuggingFace Hub (note: `model_name` says `"BiRefNet-HR"`, though the repo string is `"ZhengPeng7/BiRefNet"`!).
- **Lines 141–150 (`_warmup`):** Runs one dummy `(1, 3, 896, 896)` FP16 forward pass inside `inference_mode()` + `autocast("cuda", dtype=torch.float16)` and calls `torch.cuda.synchronize(self.device)`.

#### Inference (`segment`) & GrabCut Fallback
```python
# Lines 152–236
    def segment(self, image_bgr: np.ndarray) -> SegmentationResult:
        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        start_time = time.perf_counter()
        gpu_inference_time_ms = 0.0

        if self.model is not None and DEVICE_MGR.has_cuda:
            padded_rgb, scale, pad_left, pad_top = letterbox_pad(image_rgb, CONFIG.models.birefnet_input_size)
            tensor_in = torch.from_numpy(padded_rgb).permute(2, 0, 1).unsqueeze(0).to(
                device=self.device, dtype=torch.float16
            ) / 255.0
            tensor_in = (tensor_in - self.mean) / self.std

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(tensor_in)
                    pred = outputs[-1].sigmoid() if isinstance(outputs, (list, tuple)) else outputs.sigmoid()
            end_event.record()
            torch.cuda.synchronize(self.device)
            gpu_inference_time_ms = float(start_event.elapsed_time(end_event))

            pred_np = pred.squeeze().cpu().numpy()
            raw_mask = (pred_np * 255.0).astype(np.uint8)
            alpha_mask = unpad_mask(raw_mask, (h, w), scale, pad_left, pad_top)
        else:
            # GrabCut fallback initialized with Otsu contour bounding box
            ...
            cv2.grabCut(image_bgr, mask_gc, rect, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)
            alpha_mask = np.where((mask_gc == 2) | (mask_gc == 0), 0, 255).astype('uint8')
            gpu_inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        fg_points = cv2.findNonZero(alpha_mask)
        bx, by, bw, bh = cv2.boundingRect(fg_points) if fg_points is not None else (0, 0, w, h)
        b, g, r = cv2.split(image_bgr)
        cutout_bgra = cv2.merge([b, g, r, alpha_mask])
        return SegmentationResult(...)
```
- **Line 176:** BiRefNet outputs a list of multi-scale logits during forward; taking `outputs[-1].sigmoid()` selects the highest-resolution final prediction map.
- **Line 181:** `pred.squeeze().cpu().numpy()` converts `(1, 1, 896, 896)` FP16 GPU tensor → `(896, 896)` NumPy array → `uint8` `0–255` alpha matte.
- **Lines 191–213 (Fallback):** Otsu threshold (`THRESH_BINARY_INV`) finds the largest contour, expands bbox by 5 px on each side (falling back to centered 80% box `[0.1w, 0.1h, 0.8w, 0.8h]` if empty), runs 3 iterations of `cv2.grabCut`, and binarizes foreground (`0` or `255`).
- **Lines 216–224:** Computes tight bbox from `alpha_mask` non-zero pixels and stacks `[b, g, r, alpha_mask]` into BGRA cutout.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Portrait Saree Photo (`1000×2000`) on Tesla T4
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `159` → `37–38` | `letterbox_pad(img, (896, 896))` | `scale=0.448`, `nw=448, nh=896`, `pad_left=224, pad_top=0` | Height is limiting side (`896/2000`) |
| 2 | `162–166` | Tensor prep | `(1, 3, 896, 896) float16` on `cuda:0`, normalized | Matches model input & pre-allocated `mean`/`std` |
| 3 | `172–179` | Forward pass + CUDA Events | `gpu_inference_time_ms ≈ 180–280 ms` | Measured directly on GPU clock |
| 4 | `181–185` | `unpad_mask(raw_mask, (2000,1000), ...)` | Crops `[:, 224:672]`, resizes to `(1000, 2000)` | Aspect ratio 100% preserved |
| 5 | `216–224` | `findNonZero` + `cv2.merge` | `cutout_bgra: (2000, 1000, 4) uint8` | Ready for Stage F/G |

#### Failure / Edge Path — CPU Laptop (No CUDA) & Bright Object on Dark Table
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `89–92` | `_load_model()` | `self.model = None` | `has_cuda=False` triggers GrabCut fallback |
| 2 | `194` | `THRESH_BINARY_INV + OTSU` | Selects the *dark table* instead of the bright white idol! | Unlike Stage B, fallback hardcodes `BINARY_INV` without border polarity check |
| 3 | `204` | `bw = min(w - x, bw + 10)` | Full-frame rect passed to GrabCut | GrabCut degrades when the seed box covers the whole image |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`CONFIG.models`), `L1.3` (`DEVICE_MGR`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.8` (`orchestrator.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *BiRefNet-HR vs YOLOv8-Seg / U2Net:* YOLO outputs coarse polygon masks that clip delicate filigree, jewellery chains, and saree tassels. BiRefNet outputs soft continuous alpha mattes suitable for marketplace compositing.
  - *Letterboxing vs naive square resize:* Naive resizing breaks aspect ratios, skewing bbox proportions and wasting edge fidelity along long axes.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Hardcoded `model_name="BiRefNet-HR"` vs repo `"ZhengPeng7/BiRefNet"` (lines 75, 112):** Audit metadata claims `BiRefNet-HR` / `epoch_244_fp16` even when loading default `ZhengPeng7/BiRefNet` OR running the CPU **GrabCut** fallback! Huge provenance gap.
  2. **Operator precedence bug on line 108:** Missing parentheses around `any(safetensors) or any(pth) or any(bin)`.
  3. **GrabCut fallback lacks `product_bbox` crash safety:** If `rect` has `bw == 0` or `bh == 0` (degenerate contour), `cv2.grabCut` raises `cv2.error`.
  4. **CUDA Events recreated per call & unused `DEVICE_MGR.get_stream()`:** Minor overhead, and `F`, `Image`, `os`, `tw`, `th` are unused.
  5. **`trust_remote_code=True` supply-chain risk (line 119):** Executes arbitrary Python downloaded from HuggingFace Hub without pinning a `revision` commit hash.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is `torch.cuda.Event` preferred over `time.perf_counter()` when benchmarking GPU inference?"*
     **A:** `time.perf_counter()` measures CPU wall time. Unless you synchronize before *both* start and stop, async kernel launches make the timed block look artificially fast (`0.2 ms`) while work executes later. CUDA events record timestamps directly inside the GPU command stream.
  2. **Q:** *"What does `letterbox_pad` protect against during segmentation, and why fill with `[128, 128, 128]`?"*
     **A:** It protects aspect ratios (so tall sarees don't squash). Mid-gray `128` sits near the ImageNet zero-centered mean (`0.485–0.406 ≈ 0.45 → 115`), reducing sharp artificial boundary gradients that confuse attention/convolutional layers near the image edge.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Pass an all-black `(500, 500, 3)` NumPy array to `BiRefNetSegmenter().segment(blank)` on CPU (GrabCut fallback). Observe what `rect` Otsu produces and what happens when `cv2.grabCut` runs on a degenerate rectangle.
- **Rebuild-From-Scratch Target:** Delete and rewrite `letterbox_pad` and `unpad_mask` (Lines 33–64) from memory, verifying round-trip shape equality across odd dimensions (`533×777` → `(896, 896)` → `(533, 777)`).

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `segment()` multiply `pred_np` by `255.0` after `.sigmoid()`?
   <details><summary>Reveal Answer</summary>`.sigmoid()` outputs probabilities in `[0.0, 1.0]`. OpenCV masks and 4-channel BGRA PNG cutouts expect an `8-bit` unsigned integer (`uint8`) alpha channel ranging from `0` (transparent) to `255` (opaque).</details>
2. **Code-Trace:** An input image is `1200×600` (width=1200, height=600) with `target_size=(896, 896)`. What are `scale`, `nw`, `nh`, `pad_left`, and `pad_top`?
   <details><summary>Reveal Answer</summary>`scale = min(896/1200, 896/600) = 0.7467`. `nw = 896`, `nh = 448`. `pad_left = 0`, `pad_top = (896 - 448) // 2 = 224`.</details>
3. **Production Failure:** When running on a CPU machine where `self.model is None`, what does `SegmentationResult.model_name` say in the saved Product Master audit JSON?
   <details><summary>Reveal Answer</summary>It misleadingly reports `"BiRefNet-HR"` / `"epoch_244_fp16"` even though OpenCV GrabCut produced the mask! Audit logs should switch `model_name` to `"GrabCut-Fallback"`.</details>

---
### v3.1 Surgical Code Sync (`pipeline/stage_cd_segmentation.py`, Lines 108–129 & 196–226)

```python
# Lines 108-115 (fixed operator precedence)
                elif cand.is_dir() and (
                    any(cand.glob("*.safetensors"))
                    or any(cand.glob("*.pth"))
                    or any(cand.glob("*.bin"))
                ):
                    local_target = cand
                    break

# Lines 126-127 (honest model name)
            self.model_name = "BiRefNet-HR" if local_target else "BiRefNet"
            self.model_version = Path(repo_or_path).name if local_target else "ZhengPeng7/BiRefNet_fp16"

# Lines 197-226 (border-aware Otsu + degenerate bbox guard + honest GrabCut provenance)
            border_pixels = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
            center_roi = gray[int(h * 0.25):max(int(h * 0.25) + 1, int(h * 0.75)), int(w * 0.25):max(int(w * 0.25) + 1, int(w * 0.75))]
            thresh_type = cv2.THRESH_BINARY_INV if float(np.median(border_pixels)) >= float(np.median(center_roi)) else cv2.THRESH_BINARY
            ...
            if bw < 2 or bh < 2 or (x == 0 and y == 0 and bw >= w and bh >= h):
                x, y, bw, bh = max(1, int(w * 0.05)), max(1, int(h * 0.05)), max(2, int(w * 0.9)), max(2, int(h * 0.9))
            ...
            active_model_name = "GrabCut-Fallback"
            active_model_version = "opencv_grabcut_v1"
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Operator precedence bug on `cand.is_dir() and (...)` resolved (`line 108`).
- **FIXED:** CPU fallback no longer masquerades as `BiRefNet-HR` / `epoch_244_fp16` — now emits `GrabCut-Fallback` / `opencv_grabcut_v1` (`lines 225–226`).
- **FIXED:** Degenerate full-frame/tiny GrabCut rect guarded (`line 213`).
- **NOTE:** `self.model_name` still initializes to `"BiRefNet-HR"` on line 74 before `_load_model()`, so callers should always read `SegmentationResult.model_name` (which uses `active_model_name`).

