# Level 2.2 — Stage B: Actionable Quality Gate (`pipeline/stage_b_quality.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 2.2 — Stage B: Actionable Quality Gate`
- **Strict Prerequisites:** `L1.2` (`QualityGateConfig`, `CONFIG`)
- **Exact Source Scope:** `pipeline/stage_b_quality.py` (`Lines 1–128` — `QualityAssessmentResult`, `SELLER_MESSAGES`, `QualityGateStage`)
- **What You Will Own After This Level:**
  1. Explain the math behind **Laplacian variance** blur detection, exposure/glare luminance metrics, and adaptive **Otsu thresholding** foreground framing checks.
  2. Trace the exact priority order of seller feedback codes (`BLURRY` → `TOO_DARK` → `TOO_BRIGHT` → `TOO_SMALL` → `CUT_OFF_FRAME` → `OK`).
  3. Identify the real heuristic limitations (e.g., busy backgrounds fooling Otsu, unused `min_edge_margin_px`, `evaluate_file` misreporting unreadable files as `"BLURRY"`).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Imagine a friendly photography assistant standing beside a village artisan before they hit "Upload". Instead of saying *"Error: Laplacian variance 42.3, luminance 28.1"*, the assistant looks at the phone photo on CPU in ~15 milliseconds and says something human:
- *"The photograph is blurry. Please hold your phone steady and tap to focus."*
- *"The photograph is too dark. Please move to a brighter area."*
- *"The product appears too small. Please move the camera closer."*

Stage B runs **before** the expensive GPU matting model (`BiRefNet-HR`) so unusable photos get instant feedback instead of wasting GPU time.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **OpenCV BGR Channel Order:** `cv2.imread` loads images as `uint8` NumPy arrays of shape `(H, W, 3)` in **Blue-Green-Red** order, NOT RGB. `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` converts to single-channel `(H, W)` luminance.
- **Laplacian Variance (Focus Measure):** The **Laplacian** $\nabla^2 I$ is a second-order derivative operator highlighting rapid intensity transitions (edges). Sharp photos have strong positive/negative edge spikes → high variance. Blurry photos smear edges out → near-zero variance.
  ```python
  laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
  ```
  `CV_64F` is essential—`uint8` would clip negative derivatives to 0 and destroy half the signal!
- **Otsu's Method (`cv2.THRESH_OTSU`):** Automatically picks a single threshold separating histogram into two clusters (foreground vs background) by minimizing intra-class variance.
- **Morphological Closing (`cv2.MORPH_CLOSE`):** Dilation followed by erosion with a `7×7` structuring element; seals tiny holes/gaps inside the binary product silhouette before finding contours.
- **Perimeter vs Center Polarity Trick:** Comparing median border brightness vs median center brightness chooses whether the product is darker than its background (`THRESH_BINARY_INV`) or brighter (`THRESH_BINARY`).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Input:** `image_bgr: np.ndarray` of shape `(H, W, 3)`, dtype `uint8` (or `file_path: Path` in `evaluate_file`).
- **Config Used (`QualityGateConfig`):** `min_laplacian_variance` (`100.0`), `min_mean_luminance` (`40.0`), `max_mean_luminance` (`220.0`), `max_clipped_highlight_ratio` (`0.15`), `min_product_coverage_ratio` (`0.15`).
- **Output (`QualityAssessmentResult`):**
  - `passed: bool`
  - `feedback_code: str` — one of `"OK"`, `"BLURRY"`, `"TOO_DARK"`, `"TOO_BRIGHT"`, `"TOO_SMALL"`, `"CUT_OFF_FRAME"`
  - `seller_message: str` — human-friendly sentence from `SELLER_MESSAGES`
  - `sharpness_variance: float`, `mean_luminance: float`, `product_coverage_ratio: float`, `edge_margin_px: int`

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Result Schema & Seller-Friendly Messages
```python
# Lines 15–32
@dataclass
class QualityAssessmentResult:
    passed: bool
    feedback_code: str  # OK, BLURRY, TOO_DARK, TOO_BRIGHT, TOO_SMALL, CUT_OFF_FRAME
    seller_message: str
    sharpness_variance: float
    mean_luminance: float
    product_coverage_ratio: float
    edge_margin_px: int

SELLER_MESSAGES = {
    "OK": "Photo quality is good.",
    "BLURRY": "The photograph is blurry. Please hold your phone steady and tap to focus.",
    "TOO_DARK": "The photograph is too dark. Please move to a brighter area or turn on lights.",
    "TOO_BRIGHT": "The photograph is too bright or has excessive glare. Please avoid direct harsh flash.",
    "TOO_SMALL": "The product appears too small. Please move the camera closer to the product.",
    "CUT_OFF_FRAME": "Parts of the product are cut off. Please capture the entire product in the frame."
}
```
- Maps machine-readable enum strings (`feedback_code`) to actionable English UI copy (ready for localization in Flutter).

#### Sharpness, Exposure & Downscaled Foreground Isolation
```python
# Lines 34–71
class QualityGateStage:
    def __init__(self, config: Optional[QualityGateConfig] = None):
        self.cfg = config or CONFIG.quality

    def evaluate(self, image_bgr: np.ndarray) -> QualityAssessmentResult:
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Sharpness via Laplacian variance
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # 2. Exposure & Luminance
        mean_lum = float(np.mean(gray))
        high_clip_ratio = float(np.sum(gray >= 250) / (h * w))

        # 3. Dynamic Foreground Isolation
        scale = 512.0 / max(h, w)
        small_gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
        blurred = cv2.GaussianBlur(small_gray, (5, 5), 0)
        h_s, w_s = small_gray.shape[:2]

        # Determine background illuminance from perimeter pixels
        border_pixels = np.concatenate([
            small_gray[0, :], small_gray[-1, :],
            small_gray[:, 0], small_gray[:, -1]
        ])
        bg_median = float(np.median(border_pixels))
        center_roi = small_gray[int(h_s * 0.25):int(h_s * 0.75), int(w_s * 0.25):int(w_s * 0.75)]
        center_median = float(np.median(center_roi))

        # Dynamic threshold polarity based on background tone
        thresh_type = cv2.THRESH_BINARY_INV if bg_median >= center_median else cv2.THRESH_BINARY
        _, thresh = cv2.threshold(blurred, 0, 255, thresh_type + cv2.THRESH_OTSU)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
```
- **Line 43:** Laplacian computed on **full resolution** `gray` (downscaling would artificially blur/alter the threshold).
- **Lines 46–47:** Mean luminance + fraction of blown-out pixels (`gray >= 250`).
- **Lines 50–52:** Downscales longest side to `512 px` purely for fast contour framing (saves CPU time on 12 MP smartphone shots).
- **Lines 56–62:** Samples all 4 image edges (`border_pixels`) vs central 50%×50% box (`center_roi`) using **median** (robust against outliers) to decide polarity.
- **Lines 65–70:** Applies `5×5` Gaussian pre-blur → Otsu threshold → `7×7` morphological close → external contour extraction.

#### Bounding Box, Edge Margin & Priority Decision Tree
```python
# Lines 72–127
        product_area_ratio = 0.5
        touching_edges_count = 0
        min_margin = min(w, h)
        
        if contours:
            largest = max(contours, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(largest)
            bx, by, bw, bh = int(bx / scale), int(by / scale), int(bw / scale), int(bh / scale)
            bbox_area = bw * bh
            product_area_ratio = float(bbox_area / (h * w))
            
            # Check edge intersections (touching within 3px)
            if bx <= 3: touching_edges_count += 1
            if by <= 3: touching_edges_count += 1
            if (w - (bx + bw)) <= 3: touching_edges_count += 1
            if (h - (by + bh)) <= 3: touching_edges_count += 1
            min_margin = min(bx, by, max(0, w - (bx + bw)), max(0, h - (by + bh)))

        # Gate Evaluation logic in priority order
        if laplacian_var < self.cfg.min_laplacian_variance:
            code = "BLURRY"
        elif mean_lum < self.cfg.min_mean_luminance:
            code = "TOO_DARK"
        elif mean_lum > self.cfg.max_mean_luminance or high_clip_ratio > self.cfg.max_clipped_highlight_ratio:
            code = "TOO_BRIGHT"
        elif product_area_ratio < self.cfg.min_product_coverage_ratio:
            code = "TOO_SMALL"
        # Only trigger CUT_OFF_FRAME if product is clipped on multiple sides or fills entire frame
        elif touching_edges_count >= 3 or (touching_edges_count >= 2 and product_area_ratio > 0.88):
            code = "CUT_OFF_FRAME"
        else:
            code = "OK"

        passed = (code == "OK")
        return QualityAssessmentResult(
            passed=passed,
            feedback_code=code,
            seller_message=SELLER_MESSAGES[code],
            sharpness_variance=laplacian_var,
            mean_luminance=mean_lum,
            product_coverage_ratio=product_area_ratio,
            edge_margin_px=min_margin
        )

    def evaluate_file(self, file_path: Path) -> QualityAssessmentResult:
        img = cv2.imread(str(file_path))
        if img is None:
            return QualityAssessmentResult(
                passed=False, feedback_code="BLURRY",
                seller_message="Unable to read image.",
                sharpness_variance=0.0, mean_luminance=0.0,
                product_coverage_ratio=0.0, edge_margin_px=0
            )
        return self.evaluate(img)
```
- **Lines 72–74:** Default fallback when no contours exist assumes `product_area_ratio = 0.5` (passes!).
- **Lines 76–87:** Picks largest contour by area, scales bbox back to original resolution, counts how many of the 4 frame edges the bbox comes within `<= 3 px` of, and records `min_margin`.
- **Lines 90–103:** Strict short-circuiting priority ladder: `BLURRY` > `TOO_DARK` > `TOO_BRIGHT` > `TOO_SMALL` > `CUT_OFF_FRAME` > `OK`. Notice `CUT_OFF_FRAME` intentionally requires `>= 3` touching edges OR `>= 2` with `> 88%` coverage so sarees/tall vases resting near the bottom edge aren't falsely rejected.
- **Lines 117–126:** Convenience wrapper loading from disk; returns `feedback_code="BLURRY"` if `cv2.imread` fails!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Clear Terracotta Pot on Table (`1000×1000`)
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `43` | `Laplacian(gray, CV_64F).var()` | `342.5` | Sharp edges (`>= 100.0`) |
| 2 | `46–47` | `mean_lum`, `high_clip_ratio` | `145.2`, `0.02` | Good exposure, minimal glare |
| 3 | `50–65` | Downscale `512×512`, `bg=210, center=95` | `THRESH_BINARY_INV + OTSU` | Dark pot on lighter wall |
| 4 | `77–87` | Largest contour bbox | `product_area_ratio=0.42`, `touching_edges_count=0`, `min_margin=140` | Well-centered |
| 5 | `90–105` | Priority checks | `code="OK", passed=True` | Cleared all gates |

#### Failure / Edge Path — Dark Blurred Night Photo & Pure-White Studio Product
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `43, 46` | Dim, shaky photo (`lap=35.0, lum=28.0`) | `code="BLURRY", passed=False` | `BLURRY` checked *before* `TOO_DARK` (only 1 code returned) |
| 2 | `47, 94` | Pure white background studio shot (`>15%` pixels `>= 250`) | `code="TOO_BRIGHT", passed=False` | High-key white background triggers the glare check! (Why studio/gallery uploads pass `force=True`) |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`QualityGateConfig`, `CONFIG`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.8` (`orchestrator.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Classical CV (Laplacian + Otsu) vs learned IQA neural net:* Zero GPU memory, ~10–20 ms CPU latency, and deterministic debuggable thresholds.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Unused config field:** `self.cfg.min_edge_margin_px` (12 px in `config.py:29`) is never referenced; lines 83–86 hardcode `<= 3` px!
  2. **Pure white backgrounds trigger `TOO_BRIGHT`:** Measuring `gray >= 250` over the *whole image* mistakes a clean white studio backdrop (which System 1 itself produces!) for harsh flash glare.
  3. **Texture-sensitive blur threshold:** High-frequency woven sarees pass `laplacian_var >= 100` even when mildly blurry, while smooth minimalist ceramic vases can fail `< 100` even when tack-sharp!
  4. **Misleading error code in `evaluate_file()` (line 121):** Corrupt/unreadable file returns `feedback_code="BLURRY"` with `"Unable to read image."`.
  5. **Empty-contour default passes silently (line 72):** `product_area_ratio = 0.5` means a completely flat uniform image (if somehow passing blur) wouldn't fail `TOO_SMALL`.
  6. **Unused `Path` / `Tuple`:** `Tuple` (line 9) is unused.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why would a single global `min_laplacian_variance = 100.0` perform poorly across both smooth terracotta pots and textured silk sarees?"*
     **A:** Laplacian variance scales with *edge density and image resolution*. A sharp minimal glossy bowl has few edges (low variance), whereas a slightly out-of-focus patterned saree or noisy ISO-3200 night shot has tons of high-frequency energy (high variance). In production, you normalize by resolution/resize first or pair blur detection with a noise estimator (or lightweight CNN IQA like BRISQUE/NIQE).
  2. **Q:** *"Why did line 43 pass `cv2.CV_64F` into `cv2.Laplacian`?"*
     **A:** Because `gray` is `uint8` (0–255). Second derivatives produce both negative and positive values; keeping `uint8` saturates all negative edges to 0, distorting the variance measurement.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Feed a clean white-background `1200×1200` product image (e.g., an existing `storage/products/..._marketplace.webp`) into `QualityGateStage().evaluate_file(...)`. Watch `high_clip_ratio > 0.15` reject a *perfect* studio image as `TOO_BRIGHT`! Then pass an image with added Gaussian noise over a blurry pot to see noise fool Laplacian variance.
- **Rebuild-From-Scratch Target:** Rewrite `QualityGateStage.evaluate()` returning a *list* of all failed codes (not just the first one), using `self.cfg.min_edge_margin_px`, and fixing `evaluate_file` to return `"READ_ERROR"` instead of `"BLURRY"`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does Stage B compare `bg_median` (perimeter) against `center_median` before running Otsu thresholding?
   <details><summary>Reveal Answer</summary>A dark brass idol on a white sheet needs `THRESH_BINARY_INV`, while a white marble stand on a dark table needs `THRESH_BINARY`. Picking polarity dynamically prevents Otsu from selecting the background as the "largest contour".</details>
2. **Code-Trace:** If a photo is both severely blurry (`laplacian_var=12`) AND pitch dark (`mean_lum=15`), what `feedback_code` is returned?
   <details><summary>Reveal Answer</summary>`"BLURRY"` only, because line 90 checks sharpness first inside an `if / elif` chain.</details>
3. **Production Failure:** A seller takes a photo on a clean white bedsheet occupying 40% white border around a dark pot. Why might Stage B reject it even when well-lit and sharp?
   <details><summary>Reveal Answer</summary>Line 47 counts `gray >= 250` pixels across the entire frame; bright bedsheets easily exceed `max_clipped_highlight_ratio = 0.15`, triggering `TOO_BRIGHT`.</details>

---
### v3.1 Surgical Code Sync (`pipeline/stage_b_quality.py`, Lines 84–127)

```python
# Lines 84-89
            margin = max(1, int(self.cfg.min_edge_margin_px))
            if bx <= margin: touching_edges_count += 1
            if by <= margin: touching_edges_count += 1
            if (w - (bx + bw)) <= margin: touching_edges_count += 1
            if (h - (by + bh)) <= margin: touching_edges_count += 1
            min_margin = min(bx, by, max(0, w - (bx + bw)), max(0, h - (by + bh)))

# Lines 119-127
    def evaluate_file(self, file_path: Path) -> QualityAssessmentResult:
        img = cv2.imread(str(file_path))
        if img is None:
            return QualityAssessmentResult(
                passed=False, feedback_code="READ_ERROR",
                seller_message="Unable to read image.",
                sharpness_variance=0.0, mean_luminance=0.0,
                product_coverage_ratio=0.0, edge_margin_px=0
            )
        return self.evaluate(img)
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Hardcoded `margin = 5` replaced by `self.cfg.min_edge_margin_px` (`line 84`).
- **FIXED:** Unreadable image in `evaluate_file` now reports `feedback_code="READ_ERROR"` instead of misleading `"BLURRY"` (`line 123`).
- **MINOR NOTE:** `"READ_ERROR"` is returned inline rather than listed in `SELLER_MESSAGES` dict (`lines 25–32`).

