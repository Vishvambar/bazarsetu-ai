# Level 1.3 — Dual Tesla T4 Device & Stream Manager (`core/device.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 1.3 — Dual Tesla T4 Device & Stream Manager (core/device.py)`
- **Strict Prerequisites:** `L1.1` (PyTorch & CUDA concepts)
- **Exact Source Scope:** `core/device.py` (**Lines 1–86**) — `DeviceManager` class (`__init__`, `_initialize_devices`, `get_device`, `get_stream`, `warmup`) and module-level singleton `DEVICE_MGR`.
- **What You Will Own After This Level:**
  1. Explain how `DeviceManager` discovers GPUs, gracefully degrades to CPU, detects Turing Compute 7.5, and assigns workers to `cuda:0` / `cuda:1`.
  2. Understand CUDA streams, `torch.backends.cudnn.benchmark`, and why cold-start warmup avoids latency spikes on the first real seller upload.
  3. Spot the real **import-time side effect** and **unused CUDA stream / dual-GPU assumption** flaws in `core/device.py`.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Think of `DeviceManager` as the **floor supervisor in a two-oven bakery**. When the bakery opens in the morning, the supervisor checks how many ovens (GPUs) actually work:
- Two working ovens? Oven 0 is `primary`, Oven 1 is `secondary`.
- Only one oven? Both labels point to Oven 0.
- Power out (no CUDA)? Everyone works on the countertop (`cpu`).

Before customers arrive, the supervisor briefly **preheats each oven** (`warmup()`) so the very first artisan photo doesn't wait extra seconds for CUDA kernels to compile.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`torch.cuda.is_available()` & `device_count()`:** Probe the NVIDIA driver and count visible GPUs. On Kaggle `GPU T4 x 2`, `device_count() == 2` (`cuda:0`, `cuda:1`).
- **Compute Capability (`props.major`, `props.minor`):** Identifies the GPU microarchitecture:
  - `7.5` = Turing (Tesla T4) — native FP16, no BF16.
  - `8.0` / `8.6` / `8.9` = Ampere / Ada — native FP16 & BF16.
- **`torch.backends.cudnn.benchmark = True`:** Tells cuDNN to benchmark multiple convolution algorithms on the *first* forward pass of a given input shape and cache the fastest kernel. Huge win for fixed shapes (like `896×896` BiRefNet), bad for constantly changing input sizes.
- **CUDA Streams (`torch.cuda.Stream`):** Independent FIFO command queues on a GPU so operations (e.g., H2D copy vs kernel execution) can overlap asynchronously instead of blocking the default stream.
- **`torch.inference_mode()` & `torch.cuda.synchronize(dev)`:** `inference_mode()` disables autograd tracking (less VRAM, faster dispatch). Because GPU ops are **asynchronous** in Python, `synchronize(dev)` blocks CPU execution until the GPU finishes—critical for accurate warmup and timing.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Inputs:** None (reads hardware state via `torch.cuda.*`).
- **Instance Attributes on `DEVICE_MGR`:**
  - `has_cuda: bool`
  - `device_count: int` (`0` on CPU, `1` or `2+` on GPU)
  - `devices: Dict[str, torch.device]` — always contains `"primary"` and `"secondary"`
  - `streams: Dict[str, torch.cuda.Stream]` — empty dict on CPU; contains `"primary"` and `"secondary"` on CUDA
- **Methods:**
  - `get_device(worker_id: int = 0) -> torch.device` (modulo round-robin across `device_count`)
  - `get_stream(worker_id: int = 0) -> Optional[torch.cuda.Stream]`
  - `warmup() -> None` (runs dummy `1×3×1024×1024` FP16 `Conv2d(3, 16, 3, padding=1)` per GPU)

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Imports, Logging & Constructor
```python
# Lines 1–25
"""
BazarSetu V3.0 - Dual Tesla T4 Device & Stream Manager
"""

from __future__ import annotations
import logging
import torch
from typing import Dict, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BazarSetu.Device")

class DeviceManager:
    """
    Manages dual Tesla T4 instances (cuda:0 and cuda:1).
    Enforces FP16, enables cudnn benchmark, and manages CUDA streams.
    """
    def __init__(self):
        self.has_cuda = torch.cuda.is_available()
        self.device_count = torch.cuda.device_count() if self.has_cuda else 0
        self.devices: Dict[str, torch.device] = {}
        self.streams: Dict[str, torch.cuda.Stream] = {}
        self._initialize_devices()
```
- **Line 10:** Calls `logging.basicConfig(...)` at import time! *(See Code Audit—libraries should normally not configure the root logger.)*
- **Lines 19–23:** Captures CUDA availability/count once, initializes empty dicts, and immediately probes devices inside `_initialize_devices()`.

#### Device Discovery & Stream Setup
```python
# Lines 25–54
    def _initialize_devices(self):
        if not self.has_cuda:
            logger.warning("CUDA not available. Falling back to CPU.")
            self.devices["primary"] = torch.device("cpu")
            self.devices["secondary"] = torch.device("cpu")
            return

        logger.info(f"Detected {self.device_count} CUDA devices.")
        for idx in range(self.device_count):
            dev_name = torch.cuda.get_device_name(idx)
            props = torch.cuda.get_device_properties(idx)
            total_vram_gb = props.total_memory / (1024 ** 3)
            logger.info(f"GPU {idx}: {dev_name} ({total_vram_gb:.2f} GB VRAM, Compute {props.major}.{props.minor})")
            
            # Enforce Turing optimizations
            if props.major == 7 and props.minor == 5:
                logger.info(f"Configuring GPU {idx} for Turing Architecture (Native FP16).")
            
            # Enable cuDNN benchmark for optimized conv kernels
            torch.backends.cudnn.benchmark = True

        self.devices["primary"] = torch.device("cuda:0")
        self.streams["primary"] = torch.cuda.Stream(device=self.devices["primary"])

        if self.device_count > 1:
            self.devices["secondary"] = torch.device("cuda:1")
            self.streams["secondary"] = torch.cuda.Stream(device=self.devices["secondary"])
        else:
            self.devices["secondary"] = self.devices["primary"]
            self.streams["secondary"] = self.streams["primary"]
```
- **Lines 26–30:** Clean CPU fallback—`devices["primary"]` and `devices["secondary"]` both exist, avoiding `KeyError`, while `streams` stays empty.
- **Lines 33–44:** Logs name, VRAM in GiB (`1024**3`), and compute capability. Checks `7.5` (Turing) for logging only—no hardware-specific flag is actually changed there. Line 44 turns on `cudnn.benchmark` (set inside the loop, though it is a global PyTorch flag).
- **Lines 46–54:** Creates one `Stream` on `cuda:0`. If `device_count > 1`, creates a second `Stream` on `cuda:1`; otherwise aliases `"secondary"` to `"primary"` so single-GPU machines don't crash.

#### Worker Assignment & Warmup
```python
# Lines 56–86
    def get_device(self, worker_id: int = 0) -> torch.device:
        """Assigns GPU device based on worker or batch split."""
        if not self.has_cuda:
            return torch.device("cpu")
        target_idx = worker_id % self.device_count
        return torch.device(f"cuda:{target_idx}")

    def get_stream(self, worker_id: int = 0) -> Optional[torch.cuda.Stream]:
        if not self.has_cuda:
            return None
        key = "secondary" if (worker_id % self.device_count == 1 and self.device_count > 1) else "primary"
        return self.streams.get(key)

    def warmup(self):
        """Runs a lightweight dummy forward pass on all available GPUs to eliminate cold-start spikes."""
        if not self.has_cuda:
            return
        logger.info("Performing CUDA warm-up across available GPUs...")
        for idx in range(self.device_count):
            dev = torch.device(f"cuda:{idx}")
            with torch.cuda.device(dev):
                dummy = torch.randn(1, 3, 1024, 1024, dtype=torch.float16, device=dev)
                # Simple conv warmup
                conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1).to(device=dev, dtype=torch.float16)
                with torch.inference_mode():
                    _ = conv(dummy)
                torch.cuda.synchronize(dev)
        logger.info("CUDA warm-up complete.")

DEVICE_MGR = DeviceManager()
```
- **Lines 56–61:** Modulo mapping (`worker_id % self.device_count`) spreads workers evenly across GPUs. On CPU returns `torch.device("cpu")`.
- **Lines 63–67:** Returns `None` on CPU; otherwise maps index `1` (on multi-GPU) to `"secondary"`, else `"primary"`.
- **Lines 69–83:** Warms **every** visible GPU (`range(self.device_count)`), allocating a `1×3×1024×1024` FP16 tensor and running a 3×3 `Conv2d`. Calls `synchronize(dev)` so warmup truly finishes before returning.
- **Line 85:** Instantiates global singleton `DEVICE_MGR` immediately at import time!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Kaggle `GPU T4 x 2`
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `85` → `19–20` | `import core.device` | `has_cuda=True`, `device_count=2` | Driver exposes two Tesla T4 GPUs |
| 2 | `33–44` | Loop `idx = 0, 1` | Logs `Tesla T4 (14.74 GB VRAM, Compute 7.5)`, sets `cudnn.benchmark = True` | Both GPUs are Turing sm_75 |
| 3 | `46–51` | Create streams | `devices={"primary": cuda:0, "secondary": cuda:1}`, 2 `Stream` objects | Multi-GPU branch taken |
| 4 | `60–61` | `get_device(3)` | `cuda:1` | `3 % 2 == 1` |
| 5 | `69–82` | `warmup()` | Allocates PyTorch CUDA caching context on `cuda:0` AND `cuda:1` | Loops over all `device_count` GPUs |

#### Edge / Failure Path — CPU-Only Laptop or Single-GPU Box with System 2 on `cuda:1`
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `26–30` | `DeviceManager()` (no CUDA) | `devices={"primary": cpu, "secondary": cpu}`, `streams={}` | Early return prevents CUDA calls |
| 2 | `64–65` | `get_stream(0)` | `None` | Avoids `ZeroDivisionError` on `% self.device_count` |
| 3 | `74–82` | `warmup()` on Dual-T4 where System 2 needs `cuda:1` | **PyTorch grabs CUDA context VRAM (~300–500 MB) on `cuda:1` too!** | `warmup()` initializes *every* GPU instead of only System 1's assigned `gpu_ids` |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1` (PyTorch / CUDA dependencies).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.3` (`stage_cd_segmentation.py`), `L2.4` (`stage_d_sam2.py`), `L2.8` (`orchestrator.py`), `L6.2`–`L6.3` (`api/server.py` health & executor sizing), `L6.15` (`kaggle/run_kaggle.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Single `DeviceManager` vs scattering `torch.device("cuda")` across stages:* Centralizing hardware detection prevents hard crashes when running locally on a CPU laptop or single-GPU VM.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`warmup()` touches `cuda:1` even though System 1 now defaults to `cuda:0` only:** Look ahead at the hardware split—`cuda:1` is reserved for `llama.cpp` Gemma 4 12B (~10+ GB VRAM on a 15 GB T4). Creating a PyTorch CUDA context + dummy `1024×1024` conv on `cuda:1` unnecessarily wastes VRAM on the LLM's GPU.
  2. **Unused streams:** `get_stream()` exists and allocates `torch.cuda.Stream` objects, yet the pipeline never wraps inference in `with torch.cuda.stream(...)`.
  3. **Wrong warmup shape:** Line 77 warms up `1024×1024`, whereas `CONFIG.models.birefnet_input_size` is `896×896`—so `cudnn.benchmark` still incurs its first-run tuning hit when the first `896×896` image arrives!
  4. **Side effect at import time:** Line 85 constructs `DEVICE_MGR` (calling CUDA APIs) and line 10 calls `logging.basicConfig()` merely from importing `core.device`. Also `Tuple` on line 8 is unused.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"If `torch.cuda.synchronize()` wasn't called at line 82 of `warmup()`, what could happen when measuring the first request's latency?"*
     **A:** CUDA kernel launches are asynchronous from Python's perspective. Without `synchronize()`, `warmup()` returns immediately while the GPU is still compiling/running the dummy conv—meaning the first real request still stalls waiting behind warmup work, distorting cold-start benchmarks.
  2. **Q:** *"What's the trade-off of `torch.backends.cudnn.benchmark = True` on variable-size images?"*
     **A:** It speeds up steady-state fixed-resolution inference (like letterboxed `896×896` BiRefNet) by benchmarking and caching optimal cuDNN algorithms. On dynamic shapes (every request a different `H×W`), cuDNN re-benchmarks every new shape, *increasing* latency and memory fragmentation.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `CUDA_VISIBLE_DEVICES="" python3 -c "from core.device import DEVICE_MGR; print(DEVICE_MGR.devices, DEVICE_MGR.get_device(5), DEVICE_MGR.get_stream(1))"` to verify the CPU fallback path without disabling your GPU permanently.
- **Rebuild-From-Scratch Target:** Rewrite `warmup(gpu_ids: list[int] | None = None, input_size: tuple[int, int] = (896, 896))` so it only warms the explicitly assigned GPUs at the actual model input shape—without leaking PyTorch context memory onto `cuda:1`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `DeviceManager._initialize_devices()` set `self.devices["secondary"] = self.devices["primary"]` on a 1-GPU machine?
   <details><summary>Reveal Answer</summary>So downstream callers accessing `DEVICE_MGR.devices["secondary"]` never hit a `KeyError` when running on a single-GPU machine; both logical slots degrade gracefully to `cuda:0`.</details>
2. **Code-Trace:** On a 3-GPU server, what does `DEVICE_MGR.get_stream(worker_id=2)` return?
   <details><summary>Reveal Answer</summary>`self.streams["primary"]` (on `cuda:0`) because line 66 only checks `worker_id % self.device_count == 1`; any other remainder (including `2`) falls into `else "primary"`—a subtle bug if you ever scale beyond 2 GPUs!</details>
3. **Production Failure:** Why is `DEVICE_MGR.warmup()` risky in this project's dual-T4 architecture where Gemma 4 12B owns `cuda:1`?
   <details><summary>Reveal Answer</summary>`warmup()` loops over `range(self.device_count)`, so it initializes a PyTorch CUDA context and runs a `1024×1024` conv on `cuda:1`, stealing VRAM from the tightly budgeted 15 GB T4 running Gemma 4 via `llama.cpp`.</details>

