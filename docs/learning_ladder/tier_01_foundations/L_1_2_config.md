# Level 1.2 — Central Configuration (`config.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 1.2 — Central Configuration (config.py)`
- **Strict Prerequisites:** `L1.1` (Python/tooling & environment concepts)
- **Exact Source Scope:** `config.py` (**Lines 1–105**) — module constants (`IS_KAGGLE`, `BASE_STORAGE_DIR`, `KAGGLE_INPUT_DIR`), 6 dataclasses (`QualityGateConfig`, `ModelConfig`, `PolishConfig`, `RenderingConfig`, `VerificationConfig`, `PipelineConfig`), and global singleton `CONFIG`.
- **What You Will Own After This Level:**
  1. Explain how `V3.0` switches storage and weight paths automatically between Kaggle Dual-T4 notebooks and a local workstation.
  2. Justify every numeric threshold across Quality Gate (Stage B), Model Precision (Turing FP16), Polish (Stage F), Rendering (Stage G), and Fidelity Verification (Stage H).
  3. Catch real config drift bugs (e.g., fields defined in `config.py` that downstream stages never read, and module-level paths evaluated once at import time).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Think of `config.py` as the **printed recipe card taped above the kitchen counter**. Instead of hiding numbers like "blur limit = 100" or "canvas = 1200×1200" inside seven different cooking stations, every station reads from one shared card. If a new chef moves from a home kitchen (your laptop) to a commercial kitchen (`/kaggle`), the card automatically swaps the pantry address (`BASE_STORAGE_DIR`) without changing any cooking code.

If `config.py` didn't exist, changing the color-shift safety threshold ($\Delta E_{00} < 3.0$) or image canvas size would require hunting through multiple files—risking mismatched values between the pipeline, the API, and the benchmark evaluator.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`from __future__ import annotations`:** Delays evaluation of type annotations so they are stored as strings instead of executed at import time. Prevents forward-reference errors and reduces import overhead.
- **`@dataclass` and `field(default_factory=...)`:** Automatically generates `__init__`, `__repr__`, and `__eq__`. Using a mutable object or nested dataclass directly as a class default (`quality = QualityGateConfig()`) raises `ValueError: mutable default`. `field(default_factory=QualityGateConfig)` ensures every `PipelineConfig()` instance gets its own fresh nested object.
  ```python
  @dataclass
  class Outer:
      inner: Inner = field(default_factory=Inner)  # fresh Inner per Outer()
  ```
- **`Path(__file__).resolve().parent`:** Resolves the absolute directory containing `config.py` regardless of the shell's current working directory (`cwd`). Much safer than relative paths like `"./storage"`.
- **Why Turing (Tesla T4, Compute 7.5) Must Use `float16`, Never `bfloat16`:** `bfloat16` hardware Tensor Cores were introduced in Ampere (Compute 8.0, e.g., A100/RTX 3090). On Turing (T4), `bfloat16` falls back to slow software emulation and can crash certain kernels. `float16` hits native FP16 Tensor Cores.
- **Channel/Memory Tile Alignment (`896 × 896`):** `896 = 28 × 32`. Dimensions divisible by 32 align cleanly with Tensor Core memory tiles and multi-scale encoder/decoder downsampling strides ($896 / 32 = 28$).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Filesystem check at import time:** `os.path.exists("/kaggle")` (boolean) and `Path("/kaggle/working/weights/birefnet").exists()` (inside `ModelConfig.birefnet_weights_path` factory).
- **Module-level exports:**
  - `IS_KAGGLE: bool`
  - `BASE_STORAGE_DIR: Path` → `/kaggle/working/storage` (Kaggle) or `<V3.0>/storage` (local)
  - `KAGGLE_INPUT_DIR: Path` → `/kaggle/input` (Kaggle) or `<V3.0>/weights` (local)
  - `CONFIG: PipelineConfig` — instantiated singleton holding 5 nested config dataclasses:

```text
CONFIG (PipelineConfig)
├── storage_root: Path (default = BASE_STORAGE_DIR)
├── quality: QualityGateConfig (6 numeric thresholds)
├── models: ModelConfig (precision, input_size, 2 paths, 2 GPU IDs)
├── polish: PolishConfig (4 toggles + 7 tuning scalars)
├── rendering: RenderingConfig (1200x1200, white RGB, 72% dominance, 4 shadow params)
└── verification: VerificationConfig (5 DOD acceptance gates)
```

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Imports & Environment Auto-Detection
```python
# Lines 1–16
"""
BazarSetu V3.0 - Central Configuration
Optimized for Dual NVIDIA Tesla T4 (Turing, Compute 7.5, FP16)
"""

from __future__ import annotations
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple

# Environment detection: Kaggle vs Local
IS_KAGGLE = os.path.exists("/kaggle")
BASE_STORAGE_DIR = Path("/kaggle/working/storage") if IS_KAGGLE else Path(__file__).resolve().parent / "storage"
KAGGLE_INPUT_DIR = Path("/kaggle/input") if IS_KAGGLE else Path(__file__).resolve().parent / "weights"
```
- **Line 13 (`IS_KAGGLE`):** Checks whether the `/kaggle` mount exists. Simple heuristic that works inside every Kaggle container without needing custom env vars.
- **Line 14 (`BASE_STORAGE_DIR`):** Kaggle's `/kaggle/input` is read-only, so generated outputs must go to `/kaggle/working/storage`. Locally, outputs stay inside `<repo>/storage`.
- **Line 15 (`KAGGLE_INPUT_DIR`):** Read-only model weights mount on Kaggle (`/kaggle/input`), or `<repo>/weights` locally.

#### `QualityGateConfig` (Stage B)
```python
# Lines 17–29
@dataclass
class QualityGateConfig:
    # Laplacian variance threshold for blur detection
    min_laplacian_variance: float = 100.0
    
    # Exposure thresholds (0-255 luminance scale)
    min_mean_luminance: float = 40.0   # Below this triggers TOO_DARK
    max_mean_luminance: float = 220.0  # Above this triggers TOO_BRIGHT
    max_clipped_highlight_ratio: float = 0.15 # Severe glare
    
    # Framing thresholds
    min_product_coverage_ratio: float = 0.15 # Bbox area / image area < 15% -> TOO_SMALL
    min_edge_margin_px: int = 12             # Distance to image boundary < 12px -> CUT_OFF_FRAME
```
- **Line 20:** `min_laplacian_variance = 100.0` — lower variance means fewer sharp edges (motion blur or out-of-focus shot).
- **Lines 23–25:** On 0–255 grayscale luminance: mean `< 40` is too dark; mean `> 220` is overexposed; `> 15%` pixels saturated near white (`>= 250`) indicates harsh flash glare.
- **Lines 28–29:** Product bounding box must occupy `>= 15%` of total frame area; `min_edge_margin_px = 12` is declared for edge cut-off checks *(note: see Code Audit in Section 8—Stage B actually uses `<= 3` px multi-edge counting instead of this field!)*.

#### `ModelConfig` (Stages C & D + GPU Assignment)
```python
# Lines 31–52
@dataclass
class ModelConfig:
    # Model Precision: Tesla T4 REQUIRES float16. Never use bfloat16 on Turing (compute 7.5)
    precision: str = "float16"
    
    # BiRefNet settings (896x896 aligns with Tensor Core 32-byte memory tiles on Turing T4)
    birefnet_input_size: Tuple[int, int] = (896, 896)
    birefnet_weights_path: Path = field(
        default_factory=lambda: (
            Path("/kaggle/working/weights/birefnet")
            if IS_KAGGLE and Path("/kaggle/working/weights/birefnet").exists()
            else KAGGLE_INPUT_DIR / "birefnet"
        )
    )
    
    # SAM 2 Fallback settings
    sam2_config_name: str = "sam2.1_hiera_b+.yaml"
    sam2_weights_path: Path = field(default_factory=lambda: KAGGLE_INPUT_DIR / "sam2" / "sam2.1_hiera_base_plus.pt")
    
    # Dual GPU allocation
    gpu_primary: int = 0    # cuda:0
    gpu_secondary: int = 1  # cuda:1
```
- **Lines 34 & 37:** Enforces `float16` and `896×896` input size (a balanced trade-off below 1024×1024 to stay under the `< 400 ms` T4 latency target while preserving thin edges).
- **Lines 38–44:** `lambda` default factory prefers writable Kaggle working weights (if downloaded during a session) before falling back to read-only `/kaggle/input/birefnet` (or local `weights/birefnet`).
- **Lines 47–48:** SAM 2.1 Hiera Base+ config and checkpoint path.
- **Lines 51–52:** `gpu_primary = 0` (`cuda:0`) and `gpu_secondary = 1` (`cuda:1`).

#### `PolishConfig` (Stage F)
```python
# Lines 54–70
@dataclass
class PolishConfig:
    # Stage F: Deterministic Photographic Polish
    enable_auto_white_balance: bool = True
    white_balance_percentile: float = 95.0
    
    enable_adaptive_gamma: bool = True
    target_midtones_luminance: float = 128.0
    
    enable_bilateral_denoise: bool = True
    denoise_diameter: int = 5
    denoise_sigma_color: float = 40.0
    denoise_sigma_space: float = 40.0
    
    enable_unsharp_mask: bool = True
    unsharp_radius: float = 1.2
    unsharp_amount: float = 0.6
```
- **Lines 57–58:** Feature flag for Shades-of-Gray white balance. `white_balance_percentile = 95.0` is declared here *(see Code Audit—unused in `stage_f_polish.py`!)*.
- **Lines 60–61:** Target mean foreground luminance of `128.0` (middle gray on 0–255).
- **Lines 63–66:** Bilateral filter neighborhood diameter `5`, color sigma `40.0`, spatial sigma `40.0` (smooths flat grain while keeping strong edges crisp).
- **Lines 68–70:** Gaussian blur sigma `1.2` and blend weight `0.6` for subtle texture sharpening (weave, wood grain, engraving).

#### `RenderingConfig` & `VerificationConfig` (Stages G & H)
```python
# Lines 72–93
@dataclass
class RenderingConfig:
    # Stage G: Marketplace Grounding & Canvas
    canvas_width: int = 1200
    canvas_height: int = 1200
    canvas_bg_color: Tuple[int, int, int] = (255, 255, 255) # Pure White
    target_visual_dominance: float = 0.72 # 72% coverage (within 60%-80% requirement)
    
    # Grounded mathematical contact occlusion shadow
    shadow_opacity: float = 0.38
    shadow_vertical_scale: float = 0.18 # Flattened ellipse ratio relative to product width
    shadow_horizontal_scale: float = 0.85
    shadow_blur_ksize: int = 31

@dataclass
class VerificationConfig:
    # Stage H: Acceptance gates
    max_delta_e00: float = 3.0       # Color fidelity must be < 3.0
    min_boundary_f1: float = 0.92     # Boundary F1-score >= 0.92
    min_segmentation_iou: float = 0.94 # Segmentation IoU >= 0.94
    max_gpu_latency_ms: float = 400.0 # GPU inference latency < 400 ms
    max_e2e_turnaround_s: float = 3.5  # End-to-end time < 3.5 s
```
- **Lines 75–78:** Square `1200×1200` pure white canvas (`(255, 255, 255)`) matching ONDC/Amazon marketplace hero specs; `0.72` is actually used as the max bounding box linear scale factor (`min(cw, ch) * 0.72 = 864 px`, which gives at most `0.72² = 51.8%` *area* coverage—note the subtle distinction!).
- **Lines 81–84:** Contact shadow parameters (opacity `0.38`, ellipse width `85%` of product width, height `18%`, odd Gaussian kernel `31`).
- **Lines 89–93:** Direct copy of `System1_DOD.txt` quantitative acceptance targets.

#### Root Container & Singleton
```python
# Lines 95–104
@dataclass
class PipelineConfig:
    storage_root: Path = BASE_STORAGE_DIR
    quality: QualityGateConfig = field(default_factory=QualityGateConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    polish: PolishConfig = field(default_factory=PolishConfig)
    rendering: RenderingConfig = field(default_factory=RenderingConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)

CONFIG = PipelineConfig()
```
- **Lines 95–104:** Composes all sub-configs into one immutable-by-convention tree and instantiates the module-level `CONFIG` singleton once when `config` is first imported.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Kaggle Dual-T4 Notebook Startup
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `13` | `os.path.exists("/kaggle")` | `IS_KAGGLE = True` | Running inside Kaggle container |
| 2 | `14–15` | Path ternaries | `BASE_STORAGE_DIR = Path('/kaggle/working/storage')`, `KAGGLE_INPUT_DIR = Path('/kaggle/input')` | Separates writable outputs from read-only inputs |
| 3 | `38–44` | `birefnet_weights_path` factory | `Path('/kaggle/working/weights/birefnet')` if it exists, else `Path('/kaggle/input/birefnet')` | Prefers freshly downloaded session weights |
| 4 | `104` | `CONFIG = PipelineConfig()` | Singleton created with all 5 sub-configs | Ready for import by all tiers |

#### Edge / Failure Path — Local Machine Running Tests That Mutate `CONFIG.storage_root`
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `13` | `os.path.exists("/kaggle")` | `IS_KAGGLE = False` | Local Linux workstation |
| 2 | `14` | `BASE_STORAGE_DIR` | `<V3.0>/storage` | Anchored to `config.py`'s file path |
| 3 | `104` | Test sets `CONFIG.storage_root = Path(tmpdir)` | Global singleton mutated in place | Any code holding a reference to `CONFIG` sees the new path; if a test fails without `try/finally`, later tests write to the deleted temp dir |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1` (Python stdlib, environment concepts).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.2`–`L2.8` (all System 1 stages except Stage A), `L3.6`–`L3.7` (`visual_search.py`), `L4.8` (`system3/engine.py`), `L5.4`–`L5.5` (`system4`), `L6.2`–`L6.6` (`api/server.py`), `L6.8`, `L6.15`.

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Typed `@dataclass` vs raw JSON/YAML dict:* Dataclasses give IDE autocomplete, type hints, zero external dependencies (no PyYAML), and fail loudly on attribute typos (`CONFIG.quality.min_blur` raises `AttributeError` instead of silently returning `None` from `.get()`).
  - *Environment auto-detect vs mandatory `--env` flag:* Auto-detecting `/kaggle` keeps notebook commands short for fast hackathon/Kaggle iteration.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Two unused config fields:** `QualityGateConfig.min_edge_margin_px` (line 29) and `PolishConfig.white_balance_percentile` (line 58) are never read by Stage B or Stage F—silent config drift!
  2. **Mutable global singleton (`CONFIG`):** `PipelineConfig` is not `frozen=True`. Tests mutate `CONFIG.storage_root` directly, and `birefnet_weights_path` caches `exists()` at import time.
  3. **Comment vs math mismatch on line 78:** `target_visual_dominance = 0.72` is commented as "72% coverage", whereas Stage G uses `0.72` as the *linear* bounding-box cap (`0.72 × 1200 = 864 px`), producing at most ~51.8% *area* coverage for a square product.
  4. **System 2/3/4 configs live outside `config.py`:** Only System 1 configs are centralized here; System 2 reads `os.getenv` directly inside `system2/engine.py` and `system2/siglip_encoder.py`.
  5. **No env-var overrides on `QualityGateConfig` / `ModelConfig`:** Tuning thresholds in production requires editing source code instead of changing env vars or YAML.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why must `default_factory` be used in `PipelineConfig` (lines 98–102) instead of `quality: QualityGateConfig = QualityGateConfig()`?"*
     **A:** Python dataclasses prohibit mutable defaults because all instances would share the exact same nested object reference—mutating `cfg1.quality.min_laplacian_variance` would silently corrupt `cfg2`. `default_factory` constructs a fresh instance per `PipelineConfig()`.
  2. **Q:** *"Why does `config.py` pin `precision = 'float16'` with a warning against `bfloat16`?"*
     **A:** Tesla T4 uses NVIDIA's Turing architecture (Compute Capability 7.5), which only has native FP16 Tensor Cores. `bfloat16` Tensor Cores arrived with Ampere (SM 8.0). Using `bf16` on T4 causes unsupported-kernel errors or drastically slower FP32/software emulation.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `python3 -c "from config import CONFIG; print(CONFIG.quality.min_edge_margin_px, CONFIG.models.birefnet_weights_path)"` and then grep for `min_edge_margin_px` and `white_balance_percentile` across the repo to confirm neither is wired into Stage B or Stage F.
- **Rebuild-From-Scratch Target:** Rewrite `PipelineConfig` and its 5 sub-configs using `frozen=True` dataclasses plus a helper `load_config(env: str)` factory that supports explicit `"kaggle"` / `"local"` / `"test"` modes without relying on import-time `os.path.exists("/kaggle")`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `config.py` check `Path("/kaggle/working/weights/birefnet").exists()` before falling back to `/kaggle/input/birefnet`?
   <details><summary>Reveal Answer</summary>`/kaggle/input` is read-only. If weights were downloaded dynamically during a notebook session into writable `/kaggle/working/weights/birefnet`, that path should take precedence over an unmounted `/kaggle/input/birefnet` dataset.</details>
2. **Code-Trace:** If you set `CONFIG.rendering.target_visual_dominance = 0.72` on a `1200×1200` canvas, how many pixels wide is the bounding box cap, and what is the maximum *area* fraction a square product occupies?
   <details><summary>Reveal Answer</summary>Linear cap = `0.72 * 1200 = 864 px`. Maximum area fraction = `(864 * 864) / (1200 * 1200) = 0.5184` (51.84%), not 72%.</details>
3. **Production Failure:** A colleague creates two `System1Pipeline` objects in one Python process with different desired storage directories and modifies `CONFIG.storage_root` for the second one. What happens to the first pipeline?
   <details><summary>Reveal Answer</summary>Because `CONFIG` is a mutable module-level singleton, any code reading `CONFIG.storage_root` dynamically (like `api/server.py` static path math) gets hijacked to the second directory, causing cross-request/cross-test storage corruption.</details>

