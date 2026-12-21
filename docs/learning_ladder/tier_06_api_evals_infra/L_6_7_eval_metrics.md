# Level 6.7 — System 1 Evaluation Metrics (`eval/metrics.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.7 — System 1 Evaluation Metrics (eval/metrics.py)`
- **Strict Prerequisites:** `L2.7` (`stage_h_fidelity.py` concepts)
- **Exact Source Scope:** `eval/metrics.py` (`Lines 1–75` — `compute_mask_iou`, `compute_boundary_f1`, `compute_delta_e00`)
- **What You Will Own After This Level:**
  1. Compare **exact dilated Boundary F1 (`tolerance_px=4`)** in `eval/metrics.py` against the stricter un-dilated version in `stage_h_fidelity.py` (`L2.7`).
  2. Trace binary IoU edge cases (both masks empty → `1.0`, one empty → `0.0`).
  3. Catch real divergence/duplication between `eval/metrics.py` and `pipeline/stage_h_fidelity.py`.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
When testing whether `BiRefNet-HR` really preserves delicate jewellery chains and terracotta colors, you need **fair mathematical rulers** comparing the AI's mask against a human-drawn ground-truth mask:
- **IoU (`compute_mask_iou`):** *"How much of the product area overlaps?"* (`0.0` = totally missed, `1.0` = pixel-identical).
- **Boundary F1 (`compute_boundary_f1`):** *"Do the outer edges hug the real shape within `±4 pixels`?"* (crucial for thin filigree where a 3-pixel shift hurts edges way more than total area!).
- **CIEDE2000 (`compute_ciede2000_delta`):** *"Did our polish alter the true foreground dye/clay colors?"*

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Asymmetric Boundary Dilation (`tolerance_px=4`):** A `1`-pixel shifted prediction edge has `0.0` *exact* overlap with a 1-pixel ground-truth edge! Dilating each boundary by a `(2*tol+1) × (2*tol+1)` (`9×9`) kernel gives fair spatial slack:
  - Precision = predicted boundary pixels landing inside *dilated* GT boundary.
  - Recall = GT boundary pixels landing inside *dilated* predicted boundary.
- **Harmonic Mean (F1):** Punishes extreme imbalance (e.g., predicting the whole image as boundary gives high recall, tiny precision → low F1).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `compute_mask_iou(pred_mask, gt_mask) -> float` (`(H, W) uint8`, binarized at `> 128`).
- `compute_boundary_f1(pred_mask, gt_mask, tolerance_px=4) -> float`.
- `compute_ciede2000_delta(orig_rgb, polished_rgb, mask) -> float`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

```python
# Lines 11–72
def compute_mask_iou(pred_mask, gt_mask) -> float:
    p_bin = pred_mask > 128; g_bin = gt_mask > 128
    intersection = np.logical_and(p_bin, g_bin).sum()
    union = np.logical_or(p_bin, g_bin).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection / union)

def compute_boundary_f1(pred_mask, gt_mask, tolerance_px=4) -> float:
    p_bin = (pred_mask > 128).astype(np.uint8)
    g_bin = (gt_mask > 128).astype(np.uint8)
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    b_pred = cv2.morphologyEx(p_bin, cv2.MORPH_GRADIENT, k1) > 0
    b_gt = cv2.morphologyEx(g_bin, cv2.MORPH_GRADIENT, k1) > 0
    pred_count, gt_count = b_pred.sum(), b_gt.sum()
    if pred_count == 0 and gt_count == 0: return 1.0
    if pred_count == 0 or gt_count == 0: return 0.0
    k_tol = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * tolerance_px + 1, 2 * tolerance_px + 1))
    b_pred_dil = cv2.dilate(b_pred.astype(np.uint8), k_tol) > 0
    b_gt_dil = cv2.dilate(b_gt.astype(np.uint8), k_tol) > 0
    precision = np.logical_and(b_pred, b_gt_dil).sum() / (pred_count + 1e-6)
    recall = np.logical_and(b_gt, b_pred_dil).sum() / (gt_count + 1e-6)
    return 0.0 if (precision + recall == 0) else float(2 * (precision * recall) / (precision + recall))

def compute_ciede2000_delta(orig_rgb, polished_rgb, mask) -> float:
    fg = mask > 128
    if not np.any(fg): return 0.0
    p1, p2 = orig_rgb[fg], polished_rgb[fg]
    try:
        from skimage import color
        return float(np.mean(color.deltaE_ciede2000(color.rgb2lab(p1.reshape(-1, 1, 3) / 255.0), color.rgb2lab(p2.reshape(-1, 1, 3) / 255.0))))
    except ImportError:
        ... # OpenCV 8-bit LAB fallback
```

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Mask Shifted 2 Pixels Right (`tolerance_px=4`)
| Step | Line(s) | Function | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `11–18` | `compute_mask_iou` | `~0.96` | Slight shift overlaps heavily |
| 2 | `40–48` | `compute_boundary_f1(..., 4)` | **`1.0`** | 2 px shift fits inside `±4 px` dilation window |

#### Failure Path — Shape Mismatch or Missing `skimage`
| Step | Line(s) | Function | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `14` | `pred_mask` `(500,500)` vs `gt_mask` `(600,600)` | Raises `ValueError` (NumPy broadcast error) | No shape guard |
| 2 | `68–72` | `ImportError` on `skimage` | Falls back to OpenCV 8-bit LAB Euclidean | Different numeric scale (`~2.5×` lightness weight)! |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1`, `L2.7` (conceptual twin).
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.8` (`benchmark_runner.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Code duplication & formula drift vs `stage_h_fidelity.py` (`L2.7`):** Two separate `compute_boundary_f1` implementations exist—one with `tolerance_px=4` & binarization (`eval/metrics.py`), one without (`stage_h_fidelity.py`)!
  2. **Square dilation kernel (`MORPH_RECT`) instead of circular (`MORPH_ELLIPSE`):** Diagonal distance tolerance becomes $4\sqrt{2} \approx 5.66\text{ px}$ instead of `4.0 px`.
  3. **`compute_ciede2000_delta` isn't even called by `benchmark_runner.py`!** (And `Optional`, `Tuple` unused on line 7.)
  4. **Inconsistent fallback (`except ImportError` here vs `except Exception` in `L2.7`).**
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is a `tolerance_px` dilation window essential in Boundary F1 scoring?"*
     **A:** Without dilation, a 1-pixel shift on a razor-thin silhouette gives `0.0` F1 even though visually the cutout is near-perfect. Dilation models human perceptual tolerance while still harshly penalizing missed handles, frayed borders, or large halo errors.
  2. **Q:** *"Why is `eval/metrics.py`'s square `9×9` dilation subtly biased?"*
     **A:** Diagonal pixels sit at distance $\sqrt{2}\cdot r$ rather than $r$, making diagonal errors 41% easier to pass than horizontal/vertical errors. A Euclidean distance transform (`scipy.ndimage.distance_transform_edt`) or `MORPH_ELLIPSE` removes that bias.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Create two identical `200×200` masks with a `100×100` square, shift one right by `3 px`, and compare `eval.metrics.compute_boundary_f1` (`1.0`) vs `pipeline.stage_h_fidelity.compute_boundary_f1` (`< 0.5`!).
- **Rebuild-From-Scratch Target:** Unify both modules around one single `compute_boundary_f1(..., tolerance_px)` using `scipy.ndimage.distance_transform_edt`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why evaluate *both* IoU and Boundary F1 for filigree jewellery earrings?
   <details><summary>Reveal Answer</summary>A pendant's tiny hooks/chains contribute very little to total mask area (so IoU can look high even if hooks vanish), whereas Boundary F1 explicitly scores contour preservation.</details>
2. **Code-Trace:** If both `pred_mask` and `gt_mask` are all zeros, what do `compute_mask_iou` and `compute_boundary_f1` return?
   <details><summary>Reveal Answer</summary>Both return `1.0` (lines 16–17 and lines 34–35).</details>
3. **Production Failure:** `scikit-image` isn't installed in a lightweight CI runner. How does `compute_ciede2000_delta` change silently?
   <details><summary>Reveal Answer</summary>It falls back to Euclidean distance on OpenCV's `uint8` `RGB2LAB` (where `L` is scaled `0..255` instead of `0..100`), changing scores numerically against the `< 3.0` CIEDE2000 gate.</details>

---
### v3.1 Surgical Code Sync (`eval/metrics.py`, Lines 11–55)

```python
# Lines 13-14 & 27-28 (explicit shape guards instead of silent broadcasting error)
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"Mask shape mismatch: {pred_mask.shape} != {gt_mask.shape}")
```
- **FIXED:** Dilation tolerance kernel uses `cv2.MORPH_ELLIPSE` for isotropic circular distance instead of square `MORPH_RECT`.

