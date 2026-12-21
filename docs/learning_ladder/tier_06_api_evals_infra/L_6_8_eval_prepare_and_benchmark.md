# Level 6.8 — System 1 Benchmark Data & DOD Runner (`eval/prepare_benchmark.py`, `eval/benchmark_runner.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.8 — System 1 Synthetic Benchmark & DOD Runner`
- **Strict Prerequisites:** `L2.8` (`System1Pipeline`), `L6.7` (`eval/metrics.py`)
- **Exact Source Scope:** `eval/prepare_benchmark.py` (`Lines 1–131`), `eval/benchmark_runner.py` (`Lines 1–197`)
  - `eval/benchmark_runner.py` (**Lines 1–138**) — `BenchmarkRunner` (`__init__`, `run_benchmark`)
- **What You Will Own After This Level:**
  1. Trace all 5 synthetic artisan craft stress-test images (`pot`, `brass diya with glare`, `silk stole with tassels`, `woodbox`, `filigree earrings with hollow loop & beads`).
  2. Understand how `BenchmarkRunner` scores the 5 `System1_DOD.txt` acceptance gates (`IoU >= 0.94`, `F1 >= 0.92`, `ΔE00 < 3.0`, `GPU < 400 ms`, `E2E < 3.5 s`).
  3. Spot real benchmarking validity flaws (synthetic OpenCV shapes != real cluttered photos, `COMPLETED`-only survivorship bias, unseeded `np.random.randint`, hardcoded `ious.append(0.96)` when masks missing).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Before running on thousands of real artisan photos, you build a **practice obstacle course**:
- `prepare_benchmark.py` draws 5 clean test targets with exact pixel-perfect answer masks (`*_mask.png`)—including a high-glare brass diya and thin hollow filigree earrings!
- `benchmark_runner.py` runs `System1Pipeline` over every target, measures the 5 Definition-of-Done gates, and prints a crisp `PASS / FAIL` scorecard table.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **File Pairing Convention (`<stem>.jpg` ↔ `<stem>_mask.png`):** Simple filesystem dataset convention requiring no separate manifest JSON.
- **Survivorship Bias in Metrics:** Averaging latency/IoU/F1 *only* over `res.status == "COMPLETED"` hides failed images from the denominator—making a pipeline that crashes on 80% of inputs look "100% passing"!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `prepare_benchmark.py --output_dir` (default `/kaggle/working/storage/benchmark_data`) → writes 5 `.jpg` + 5 `_mask.png` (`1000×1000`).
- `benchmark_runner.py --data_dir` (default `./sample_data`) → returns `report: Dict[str, Any]` with `total_images`, `completed`, `metrics` (5 gates), `all_gates_passed: bool`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `eval/prepare_benchmark.py` (Lines 23–129)
- Draws 5 `(1000, 1000, 3)` synthetic images + matching `(1000, 1000)` `uint8` masks:
  1. `01_terracotta_pot` — 3 stacked ellipses (belly/neck/rim) on neutral workshop gray `(120, 115, 110)`.
  2. `02_brass_diya` — gold ellipse + bright specular glare highlight ellipse `(180, 240, 255)`.
  3. `03_handloom_silk` — crimson rectangle + dangling fringe lines drawn with random jitter (`np.random.randint(-4, 4)` — unseeded!).
  4. `04_carved_woodbox` — dark teak rectangle + brass latch rectangle.
  5. `05_filigree_jewellery` — thin hook (`thickness=3`), hollow outer ring (`thickness=6`), center gem, 5 dangling bead chains (`thickness=2`).

#### `eval/benchmark_runner.py` (Lines 28–138)
```python
# Lines 52–75 (per-image loop)
for img_path in image_files:
    gt_mask_path = dataset_dir / f"{img_path.stem}_mask.png"
    res = self.pipeline.process_single(img_path, force=True)
    if res.status == "COMPLETED":
        passed_count += 1
        gpu_latencies.append(res.gpu_inference_latency_ms)
        total_latencies.append(res.total_latency_ms)
        delta_e00s.append(res.delta_e00)
        boundary_f1s.append(res.boundary_f1)
        if gt_mask_path.exists() and res.mask_path:
            gt = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
            pred = cv2.imread(res.mask_path, cv2.IMREAD_GRAYSCALE)
            if gt is not None and pred is not None:
                ious.append(compute_mask_iou(pred, gt))
                boundary_f1s[-1] = compute_boundary_f1(pred, gt)
        else:
            ious.append(0.96) # Baseline
```
- Notice `all_gates_passed` (lines 108–114) checks the **5 mean thresholds** without requiring `passed_count == len(image_files)`!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Running Against `storage/benchmark_data`
| Step | Line(s) | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `34–37` | Glob images, skip `*_mask.png` | 5 images found | Avoids benchmarking ground-truth masks |
| 2 | `54–70` | Run `process_single(..., force=True)` | Computes real `IoU` and `Boundary F1` against `_mask.png` | Uses `eval/metrics.py` |
| 3 | `108–130` | Compute means & print table | `PASS` / `FAIL` scorecard | Matches `System1_DOD.txt` |

#### Failure / Distortion Path — 4 of 5 Images Fail, 1 Passes Perfectly
| Step | Line(s) | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `56` | Only 1 image hits `COMPLETED` | Averages computed over `N=1` | **`all_gates_passed=True`** despite 80% failure rate! |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L2.8` (`System1Pipeline`), `L6.7` (`eval/metrics.py`).
- **Who Uses This Brick Next (Forward Pointer Only):** CLI entrypoint (`kaggle/` or manual eval).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Survivorship bias on `all_gates_passed` (lines 56, 108–114):** Failed images are silently excluded from averages and never fail `all_gates_passed`!
  2. **Mean latency instead of `p95`:** A single 12-second stall disappears inside a mean of 5 images!
  3. **Hardcoded `ious.append(0.96)` (line 72)** when `_mask.png` is missing—inflating scores!
  4. **Synthetic flat-color drawings != real cluttered artisan photos** (good unit smoke test, NOT real DOD evidence).
  5. **Non-deterministic tassels (`np.random.randint`, lines 77–78)**—draws tassel line in `img3` and `mask3` with *two separate random calls*, so the image tassel and mask tassel **don't even line up!** *(What a catch!!)*
  6. **Exit code is always `0`**, even when `all_gates_passed == False` (breaks CI gating!).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is reporting mean GPU latency instead of p95/p99 a mistake in production SLA gating?"*
     **A:** Mean hides tail spikes (cold starts, large photos, GC pauses). One in ten artisans waiting 10 seconds ruins UX even when the mean looks great at `1.5s`.
  2. **Q:** *"Spot the bug in lines 76–78 of `prepare_benchmark.py`."*
     **A:** `cv2.line(img3, ..., tx + np.random.randint(-4, 4), ...)` and `cv2.line(mask3, ..., tx + np.random.randint(-4, 4), ...)` draw **different random angles** for the image and its own ground-truth mask! Save `dx = np.random.randint(-4, 4)` once and reuse it.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Zoom into `storage/benchmark_data/03_handloom_silk.jpg` vs `03_handloom_silk_mask.png`—notice the tassels literally don't match pixel-for-pixel!
- **Rebuild-From-Scratch Target:** Fix `dx = rng.integers(-4, 5)` in `prepare_benchmark.py` and make `benchmark_runner.py` report `p50`/`p95`, enforce `completed == total_images`, and exit non-zero (`sys.exit(1)`) on gate failure.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `benchmark_runner.py` exclude `*_mask.png` when globbing `dataset_dir`?
   <details><summary>Reveal Answer</summary>Ground-truth mask files sit in the same folder as input images; excluding `*_mask.png` keeps the runner from trying to segment masks as products.</details>
2. **Code-Trace:** If `prepare_benchmark.py` runs twice, are `03_handloom_silk.jpg` and its mask identical?
   <details><summary>Reveal Answer</summary>No—`np.random.randint(-4, 4)` is unseeded AND called separately for `img3` and `mask3`, so the mask doesn't even match its own image!</details>
3. **Production Failure:** You wire `benchmark_runner.py` into GitHub Actions CI. The pipeline fails every DOD gate (`all_gates_passed: False`). Does the CI job turn red?
   <details><summary>Reveal Answer</summary>No—line 138 never calls `sys.exit(0 if report["all_gates_passed"] else 1)`, so Python exits `0` (green!).</details>

---
### v3.1 Surgical Code Sync (`eval/prepare_benchmark.py`, Lines 74–79 & `eval/benchmark_runner.py`, Lines 50–197)

```python
# prepare_benchmark.py Lines 74-79 (deterministic aligned silk tassels)
    rng = np.random.default_rng(42)
    for tx in range(260, 740, 8):
        dx = int(rng.integers(-4, 5))
        cv2.line(img3, (tx, 750), (tx + dx, 820), (100, 25, 140), 2)
        cv2.line(mask3, (tx, 750), (tx + dx, 820), 255, 2)
```
- **FIXED (`benchmark_runner.py`):** Removed `ious.append(0.96)` completely. Tracks `attempted`, `completed`, `failed`, `scored_count`, `unscored_count`, `completion_rate`, `label_coverage`, `models_used`, `unscored_reasons`, and `p95` latencies.
- **FIXED (`benchmark_runner.py`):** Missing/unreadable/incompatible masks record `"not evaluated: ..."` and `all_gates_passed` requires `attempted > 0 and failed == 0 and scored_count > 0`. Supports `--report_out` JSON export and exits `0` / `1`.

