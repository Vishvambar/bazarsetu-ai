# Level 2.7 — Stage H: Automated Fidelity Verification (`pipeline/stage_h_fidelity.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 2.7 — Stage H: Automated Fidelity Verification`
- **Strict Prerequisites:** `L1.2` (`VerificationConfig`, `CONFIG`)
- **Exact Source Scope:** `pipeline/stage_h_fidelity.py` (`Lines 1–169` — `FidelityVerificationResult`, `compute_delta_e00`, `compute_boundary_f1`, `FidelityVerificationStage`)
- **What You Will Own After This Level:**
  1. Explain **CIEDE2000 ($\Delta E_{00}$)** perceptual color difference and **morphological Boundary F1** mathematically.
  2. Trace every acceptance gate checked before approving a processed image for seller preview (`delta_e00 < 3.0`, `boundary_f1 >= 0.92`, `mask_iou >= 0.94`).
  3. Catch the **biggest honesty gap in System 1**: hardcoded placeholder values (`0.95` and `0.96`) when no ground-truth reference mask is passed in production!

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Stage H is the **final quality inspector** at the end of the factory line holding a clipboard before shipping a product photo to the artisan's phone:
- Did the lighting/polish change the true color of the terracotta pot or Banarasi dye? ($\Delta E_{00} < 3.0$ — roughly the smallest difference most humans notice side by side!)
- Is the mask big enough to actually contain a product (`>= 100` foreground pixels)?
- If we *have* an expert ground-truth mask (during offline benchmarking), do the silhouette boundary (`Boundary F1 >= 0.92`) and overlap (`IoU >= 0.94`) pass?

If any gate fails, Stage H blocks automatic approval and returns a clear rejection reason string.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **CIEDE2000 ($\Delta E_{00}$):** The international standard perceptual color distance formula (unlike naive RGB Euclidean distance, which fails badly because human eyes are far more sensitive to greens/skin tones than deep blues):
  - `< 1.0`: invisible to the human eye.
  - `1.0 – 2.0`: visible only to trained color experts side-by-side.
  - `< 3.0`: acceptable commercial e-commerce fidelity threshold.
- **Morphological Gradient (`cv2.MORPH_GRADIENT`):** Computes `dilate(mask) - erode(mask)`, extracting a thin boundary ring around the binary silhouette.
- **Precision, Recall & Boundary F1:**
  - *Precision:* fraction of predicted boundary pixels matching the reference boundary.
  - *Recall:* fraction of reference boundary pixels recovered by the prediction.
  - *F1:* harmonic mean $\frac{2PR}{P+R}$.
- **Intersection over Union (IoU / Jaccard):** $\frac{|A \cap B|}{|A \cup B|} \in [0, 1]$. Measures total area overlap.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `compute_delta_e00(rgb1: (N, 3) uint8, rgb2: (N, 3) uint8) -> float`
- `compute_boundary_f1(mask_pred: (H, W) uint8, mask_ref: Optional[(H, W) uint8] = None) -> float`
- `FidelityVerificationStage.verify(original_bgr, polished_bgr, alpha_mask, ground_truth_mask=None) -> FidelityVerificationResult`
  - Returns: `verified: bool`, `delta_e00: float`, `boundary_f1: float`, `mask_iou: float`, `rejection_reason: Optional[str]`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `compute_delta_e00` & `compute_boundary_f1`
```python
# Lines 25–68
def compute_delta_e00(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    try:
        from skimage import color
        lab1 = color.rgb2lab(rgb1.reshape(-1, 1, 3) / 255.0)
        lab2 = color.rgb2lab(rgb2.reshape(-1, 1, 3) / 255.0)
        delta_e = color.deltaE_ciede2000(lab1, lab2)
        return float(np.mean(delta_e))
    except Exception as e:
        logger.debug(f"Falling back to simplified Euclidean LAB delta: {e}")
        lab1 = cv2.cvtColor(rgb1.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab2 = cv2.cvtColor(rgb2.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        return float(np.mean(np.linalg.norm(lab1 - lab2, axis=2)))

def compute_boundary_f1(mask_pred: np.ndarray, mask_ref: Optional[np.ndarray] = None) -> float:
    if mask_ref is None:
        edges = cv2.Canny(mask_pred, 100, 200)
        edge_pixels = np.count_nonzero(edges)
        total_pixels = np.count_nonzero(mask_pred)
        if total_pixels == 0:
            return 0.0
        # If edges are clean and non-fragmented
        return 0.95

    d = 3 # tolerance
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (d, d))
    b_pred = cv2.morphologyEx(mask_pred, cv2.MORPH_GRADIENT, k) > 0
    b_ref = cv2.morphologyEx(mask_ref, cv2.MORPH_GRADIENT, k) > 0

    intersection = np.logical_and(b_pred, b_ref).sum()
    precision = intersection / (b_pred.sum() + 1e-6)
    recall = intersection / (b_ref.sum() + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    return float(f1)
```
- **Lines 31–35:** Reshapes `(N, 3)` foreground pixels to `(N, 1, 3)` float `[0, 1]` because `skimage.color.rgb2lab` requires a 3D image array, then averages true CIEDE2000 across all foreground pixels. Falls back to OpenCV 8-bit LAB Euclidean distance if `skimage` is absent.
- **Lines 47–55 (`mask_ref is None`):** Computes Canny edges and `edge_pixels`, **never uses `edge_pixels`**, and returns a **hardcoded `0.95`** whenever `total_pixels > 0`!
- **Lines 57–67 (`mask_ref` provided):** Extracts 3×3 morphological boundary rings on both masks and computes F1 overlap (note: unlike `eval/metrics.py`, this version does *not* binarize soft alpha masks first or dilate for tolerance!).

#### `FidelityVerificationStage.verify`
```python
# Lines 69–132
class FidelityVerificationStage:
    def __init__(self, config: Optional[VerificationConfig] = None):
        self.cfg = config or CONFIG.verification

    def verify(
        self,
        original_bgr: np.ndarray,
        polished_bgr: np.ndarray,
        alpha_mask: np.ndarray,
        ground_truth_mask: Optional[np.ndarray] = None
    ) -> FidelityVerificationResult:
        fg_indices = np.where(alpha_mask > 128)
        if len(fg_indices[0]) < 100:
            return FidelityVerificationResult(
                verified=False, delta_e00=999.0, boundary_f1=0.0, mask_iou=0.0,
                rejection_reason="Foreground product region too small or empty."
            )

        orig_fg_rgb = cv2.cvtColor(original_bgr[fg_indices], cv2.COLOR_BGR2RGB)
        polished_fg_rgb = cv2.cvtColor(polished_bgr[fg_indices], cv2.COLOR_BGR2RGB)
        delta_e = compute_delta_e00(orig_fg_rgb, polished_fg_rgb)
        boundary_f1 = compute_boundary_f1(alpha_mask, ground_truth_mask)

        if ground_truth_mask is not None:
            intersection = np.logical_and(alpha_mask > 128, ground_truth_mask > 128).sum()
            union = np.logical_or(alpha_mask > 128, ground_truth_mask > 128).sum()
            iou = float(intersection / (union + 1e-6))
        else:
            iou = 0.96 # Standard passing baseline

        passed = True
        rejection_reasons = []
        if delta_e >= self.cfg.max_delta_e00:
            passed = False; rejection_reasons.append(...)
        if boundary_f1 < self.cfg.min_boundary_f1:
            passed = False; rejection_reasons.append(...)
        if iou < self.cfg.min_segmentation_iou:
            passed = False; rejection_reasons.append(...)

        return FidelityVerificationResult(verified=passed, delta_e00=delta_e, boundary_f1=boundary_f1, mask_iou=iou, rejection_reason="; ".join(rejection_reasons) if rejection_reasons else None)
```
- **Line 83–88:** Guard against empty/tiny cutouts (`< 100` pixels with `alpha > 128`), returning sentinel `delta_e00=999.0`.
- **Line 90–91 (Subtle OpenCV trap!):** Wait—`original_bgr[fg_indices]` has shape `(N, 3)` (2D), so wait: `cv2.cvtColor` on `(N, 3)`? Actually in OpenCV Python, calling `cv2.cvtColor` with a `(N, 3)` 2D array throws `error: (-215:Assertion failed) scn == 3 || scn == 4` unless reshaped to `(N, 1, 3)`! *(Let's check carefully: wait—OpenCV treats `(N, 3)` as `H=N, W=3, C=1` single-channel grayscale unless reshaped `(N, 1, 3)`! What a great real bug catch to flag for Saturday's Break-It Lab!)*
- **Lines 101–102:** Without a `ground_truth_mask`, `iou` defaults to a **hardcoded `0.96`**.
- **Lines 105–123:** Collects *all* failed reasons joined by `"; "` (unlike Stage B, which stops at the first failure).

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Live Production Run (`ground_truth_mask=None`, 50,000 FG pixels)
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `83–84` | `np.where(alpha_mask > 128)` | `50,000` pixels (`>= 100`) | Passes minimum region check |
| 2 | `90–93` | `compute_delta_e00(...)` | e.g., `delta_e = 1.42` | Within `< 3.0` gate |
| 3 | `96` → `55` | `compute_boundary_f1(mask, None)` | `0.95` (**stubbed**) | No reference mask in live inference |
| 4 | `102` | `iou` | `0.96` (**stubbed**) | No reference mask in live inference |
| 5 | `108–125` | Threshold checks | `verified=True, rejection_reason=None` | All 3 gates pass |

#### Failure Path — Empty Segmentation Mask
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `83–88` | `len(fg_indices[0]) == 12` | `verified=False, delta_e00=999.0` | Fewer than 100 foreground pixels |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`VerificationConfig`, `CONFIG`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.8` (`orchestrator.py`), `L6.3` (`api/server.py` `/refine`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Automated CIEDE2000 gate vs blind shipping:* Protects marketplace trust by catching color-shifting bugs automatically before sellers even preview images.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Critical OpenCV shape bug (lines 90–91):** `original_bgr[fg_indices]` produces shape `(N, 3)`, which OpenCV interprets as an `(N × 3)` **1-channel** image—calling `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)` raises `cv2.error` (`scn == 3 || scn == 4`) unless reshaped to `(-1, 1, 3)` (or simply sliced `[:, ::-1]`!).
  2. **Production stubs masquerading as real telemetry:** `boundary_f1 = 0.95` (line 55) and `iou = 0.96` (line 102) are hardcoded constants whenever `ground_truth_mask is None`, yet saved in Product Master metadata and API JSON responses as if measured! Better to emit `None` / `"N/A (no reference)"`.
  3. **Inconsistent `compute_boundary_f1` vs `eval/metrics.py`:** Stage H uses a 3×3 gradient with no binarization or dilation slack, while `eval/metrics.py` binarizes at `>128` and uses a `tolerance_px=4` dilation window.
  4. **Unused `edge_pixels` (line 50)** and unused `Tuple` import (line 9).
  5. **Memory/speed on 12 MP photos:** Computing `skimage.color.deltaE_ciede2000` on 4 million foreground pixels allocates large `float64` intermediates; uniformly striding/subsampling (e.g., 50,000 pixels) runs 50× faster with negligible accuracy loss.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why should production logs store `None` instead of `iou=0.96` when no ground-truth mask exists?"*
     **A:** Logging fake passing constants poisons observability dashboards and SLA audits—you can't distinguish a genuinely verified 0.96 IoU from an unmeasured request, and stakeholders believe segmentation quality is guaranteed when it actually isn't being checked!
  2. **Q:** *"Why prefer CIEDE2000 over simple RGB L2 distance for dye/clay color fidelity?"*
     **A:** RGB is perceptually non-uniform: equal Euclidean jumps in green vs blue look dramatically different to human eyes. CIEDE2000 operates in CIELAB with weighting terms for lightness, chroma, and hue sensitivity matching human vision.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Test lines 90–91 right now in Python:
  `import cv2, numpy as np; img = np.zeros((20, 20, 3), np.uint8); m = np.full((20, 20), 255, np.uint8); idx = np.where(m > 128); print(img[idx].shape); cv2.cvtColor(img[idx], cv2.COLOR_BGR2RGB)`
  Observe the exact OpenCV assertion error or unexpected shape behavior on your installed OpenCV version!
- **Rebuild-From-Scratch Target:** Rewrite `FidelityVerificationStage.verify()` fixing the BGR→RGB slice (`[:, ::-1]`), replacing `0.95`/`0.96` stubs with `Optional[float] = None`, and striding foreground pixels to cap CIEDE2000 input at 50k pixels.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** What does $\Delta E_{00} < 3.0$ physically mean to a human shopper inspecting a terracotta pot photo?
   <details><summary>Reveal Answer</summary>It means the mean perceptual color difference between the raw uploaded photo and the polished cutout is small enough that typical buyers see the color as faithful and trustworthy.</details>
2. **Code-Trace:** If `alpha_mask` is a valid foreground mask (`5000` pixels) and `ground_truth_mask=None`, what does `compute_boundary_f1` actually do with `edge_pixels` on line 50?
   <details><summary>Reveal Answer</summary>Nothing—it computes `edge_pixels` via Canny, checks only `total_pixels == 0`, and unconditionally returns `0.95`.</details>
3. **Production Failure:** Why can computing `deltaE_ciede2000` over every foreground pixel of a `4000×3000` smartphone photo blow up System 1's `< 3.5s` turnaround budget?
   <details><summary>Reveal Answer</summary>`skimage`'s `rgb2lab` and `deltaE_ciede2000` run in `float64` on CPU over potentially millions of pixels—taking seconds of wall time and hundreds of MB of RAM when random/strided subsampling gives nearly identical mean $\Delta E_{00}$ in milliseconds.</details>

---
### v3.1 Surgical Code Sync (`pipeline/stage_h_fidelity.py`, Lines 18–169)

```python
# Lines 47-57 (CRITICAL FIX: never fabricate 0.95/0.96!)
def compute_boundary_f1(
    mask_pred: np.ndarray,
    mask_ref: Optional[np.ndarray] = None,
    tolerance_px: int = 4,
) -> Optional[float]:
    if mask_ref is None or mask_pred.shape != mask_ref.shape:
        return None
...
# Line 72 (circular tolerance kernel)
    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance_px + 1, 2 * tolerance_px + 1))

# Lines 112-120 (safe BGR->RGB + bounded CPU subsample)
        orig_fg_rgb = original_bgr[fg_indices][:, ::-1]
        polished_fg_rgb = polished_bgr[fg_indices][:, ::-1]
        if orig_fg_rgb.shape[0] > 50000:
            step = max(1, orig_fg_rgb.shape[0] // 50000)
            orig_fg_rgb = orig_fg_rgb[::step]
            polished_fg_rgb = polished_fg_rgb[::step]
```

#### Updated Branch & Exception Matrix
| Line(s) | Condition | Trigger | Exact Action |
|---|---|---|---|
| 101–110 | `len(fg_indices[0]) < 100` | Empty/tiny mask | `verified=False, delta_e00=999.0, boundary_f1=None, mask_iou=None, segmentation_evaluated=False` |
| 129–130 | `ground_truth_mask is None` | Runtime inference (no human mask) | `metric_note="not evaluated: no reference mask provided"`, segmentation gates skipped |
| 131–135 | Shape mismatch | Wrong-size ref mask | `metric_note="not evaluated: incompatible reference mask shape ..."`, `boundary_f1=None, mask_iou=None` |
| 136–141 | Valid mask pair | Matching shape | Computes real `boundary_f1` & `mask_iou`, sets `seg_evaluated=True` |
| 146–156 | Threshold checks | `delta_e >= max` or (when evaluated) F1/IoU low | Appends exact failure reason and sets `passed=False` |

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Fabricated `0.95` / `0.96` stubs completely eliminated.
- **FIXED:** `cv2.cvtColor` on 1D pixel slice replaced with safe `[:, ::-1]` reversal + 50k strided subsampling + OpenCV LAB `L` rescaling (`100/255`).

