# Level 2.8 — System 1 Full Orchestrator (`pipeline/orchestrator.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 2.8 — System 1 Full Orchestrator (Stages A–H)`
- **Strict Prerequisites:** `L1.2` (`CONFIG`), `L1.3` (`DEVICE_MGR`), `L1.4`–`L1.5` (`ProductMasterManager`), `L2.1`–`L2.7` (all 7 stage modules)
- **Exact Source Scope:** `pipeline/orchestrator.py` (`Lines 1–302` — `PipelineExecutionResult`, `System1Pipeline`)
- **What You Will Own After This Level:**
  1. Trace an entire raw smartphone photograph from disk through **A → B → C/D → F → G → H → E** and back out as a `PipelineExecutionResult`.
  2. Understand why `System1Pipeline` defaults to `[self.cfg.models.gpu_primary]` (`cuda:0` only) so `cuda:1` stays free for System 2's Gemma 4 12B.
  3. Spot concurrency, error-handling, and provenance bugs (missing `Tuple` import saved only by `from __future__ import annotations`, unsorted/race-prone `process_batch` worker sharing, `stage_h` run before writing WebP files so WebP compression artifacts aren't measured).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Now that every workstation inside the photo factory is built (receiving dock `A`, quality checker `B`, scissor artist `C/D`, touch-up helper `D-SAM2`, darkroom polisher `F`, tabletop renderer `G`, inspector `H`, and filing archivist `E`), `orchestrator.py` is the **factory conveyor belt manager**.

It connects the stations in exact order, stops the belt early if Stage A or B rejects a photo (unless `force=True`), runs multi-angle photo batches (`front`, `back`, `side`, `detail`) in parallel via a `ThreadPoolExecutor`, and hands back one tidy summary receipt (`PipelineExecutionResult`) per photo.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`concurrent.futures.ThreadPoolExecutor`:** Runs multiple tasks on worker threads. In Python, threads share memory and excel at **I/O + C++/CUDA work** (OpenCV, disk writes, PyTorch forward passes) because NumPy, OpenCV, and PyTorch release the **GIL (Global Interpreter Lock)** during heavy compute.
- **`as_completed(futures)`:** Yields each future as soon as *it* finishes (not necessarily in input submission order), maximizing throughput—which is why `process_batch` sorts results afterward!
- **Stage Ordering (`E` after `F/G/H`):** Notice the naming says Stage E (Product Master) conceptually, while execution writes derived assets (`masks/`, `cutouts/`, `marketplace/`, `thumbnails/`, `metadata/`) at the *end* after Stage H scores them (raw `original/` was already saved in Stage A!).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `System1Pipeline(config: Optional[PipelineConfig] = None, gpu_ids: Optional[List[int]] = None)`
  - Default `gpu_ids = [0]` (`cuda:0` only—reserving `cuda:1` for System 2!).
- `process_single(source_image_path: Path, product_id=None, worker_id=0, force=False) -> PipelineExecutionResult`
- `process_batch(image_paths: List[Path], product_id=None, force=False) -> List[PipelineExecutionResult]`
- **`PipelineExecutionResult`:** 18 fields (`asset_id`, `product_id`, `status` in `COMPLETED|ACTION_REQUIRED|FAILED`, `seller_message`, `quality_code`, `gpu_inference_latency_ms`, `total_latency_ms`, 5 file path strings, `bounding_box`, `model_name`, `model_version`, `delta_e00`, `boundary_f1`).
- **Disk Outputs (per successful image):**
  - `masks/{asset_id}_mask.png`
  - `cutouts/{asset_id}_cutout.png`
  - `marketplace/{asset_id}_marketplace.webp` (quality `92`)
  - `thumbnails/{asset_id}_thumb.webp` (quality `85`)
  - `metadata/{asset_id}_metadata.json`

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Dataclass & Constructor
```python
# Lines 35–88
@dataclass
class PipelineExecutionResult:
    asset_id: str
    product_id: str
    status: str # COMPLETED, ACTION_REQUIRED, FAILED
    ...
    bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    model_name: str = "BiRefNet-HR"
    model_version: str = "epoch_244_fp16"
    delta_e00: float = 0.0
    boundary_f1: float = 0.0

class System1Pipeline:
    def __init__(self, config: Optional[PipelineConfig] = None, gpu_ids: Optional[List[int]] = None):
        self.cfg = config or CONFIG
        self.gpu_ids = gpu_ids if gpu_ids is not None else [self.cfg.models.gpu_primary]
        self.master_manager = ProductMasterManager(self.cfg.storage_root)

        self.stage_a = IngestionStage(self.master_manager)
        self.stage_b = QualityGateStage(self.cfg.quality)
        self.stage_f = PhotographicPolishStage(self.cfg.polish)
        self.stage_g = MarketplaceRenderingStage(self.cfg.rendering)
        self.stage_h = FidelityVerificationStage(self.cfg.verification)

        self.segmenters: Dict[int, BiRefNetSegmenter] = {}
        self.sam2_refiners: Dict[int, SAM2InteractiveRefiner] = {}
        self._init_gpu_workers()

    def _init_gpu_workers(self):
        DEVICE_MGR.warmup()
        for w_idx, gpu_idx in enumerate(self.gpu_ids):
            dev = DEVICE_MGR.get_device(gpu_idx)
            self.segmenters[w_idx] = BiRefNetSegmenter(device=dev)
            self.sam2_refiners[w_idx] = SAM2InteractiveRefiner(device=dev)
```
- **Line 50:** `Tuple` is **never imported** in lines 1–16! It only avoids a `NameError` at import time because line 6 has `from __future__ import annotations` (calling `typing.get_type_hints(PipelineExecutionResult)` would crash!).
- **Lines 63–67:** Crucial V3.0 evolution! Originally designed for Dual-T4 System 1 (`[0, 1]`), updated to default to `[0]` only so `cuda:1` stays dedicated to System 2 Gemma 4 12B.
- **Lines 82–87:** Instantiates one `BiRefNetSegmenter` and one `SAM2InteractiveRefiner` per worker slot (note: `DEVICE_MGR.warmup()` still warms all GPUs—see `L1.3` audit!).

#### `process_single()` — Stages A → B → C/D → F → G → H → E
```python
# Lines 89–235 (key control flow)
    def process_single(self, source_image_path: Path, product_id=None, worker_id=0, force=False) -> PipelineExecutionResult:
        start_time = time.perf_counter()

        # Stage A: Ingestion
        ingest_res = self.stage_a.process(source_image_path, product_id)
        if not ingest_res.valid:
            return PipelineExecutionResult(..., status="FAILED", quality_code="CORRUPT_OR_INVALID", ...)

        # Load stored original (note: reads back from disk copy in original/)
        image_bgr = cv2.imread(str(ingest_res.original_path))
        if image_bgr is None:
            return PipelineExecutionResult(..., status="FAILED", quality_code="READ_ERROR", ...)

        # Stage B: Quality Gate
        qa_res = self.stage_b.evaluate(image_bgr)
        if not qa_res.passed and not force:
            return PipelineExecutionResult(..., status="ACTION_REQUIRED", seller_message=qa_res.seller_message, quality_code=qa_res.feedback_code, ...)
        elif not qa_res.passed and force:
            logger.info(f"Quality Gate advisory: code={qa_res.feedback_code} (bypassed with force=True)")

        # Stage C & D: Segmentation & Matting
        segmenter = self.segmenters[worker_id % len(self.segmenters)]
        seg_res = segmenter.segment(image_bgr)

        # Stage F, G, H
        polish_res = self.stage_f.process(image_bgr, seg_res.mask)
        render_res = self.stage_g.render(polish_res.polished_cutout)
        fid_res = self.stage_h.verify(original_bgr=image_bgr, polished_bgr=polish_res.polished_bgr, alpha_mask=seg_res.mask)

        # Stage E: Persist derived assets
        dirs = self.master_manager.init_bundle(ingest_res.product_id)
        cv2.imwrite(str(mask_dest), seg_res.mask)
        cv2.imwrite(str(cutout_dest), polish_res.polished_cutout)
        cv2.imwrite(str(market_dest), render_res.marketplace_image, [cv2.IMWRITE_WEBP_QUALITY, 92])
        cv2.imwrite(str(thumb_dest), render_res.thumbnail_image, [cv2.IMWRITE_WEBP_QUALITY, 85])

        total_latency = (time.perf_counter() - start_time) * 1000.0
        record = ProcessingAssetRecord(...)
        meta_dest = self.master_manager.save_metadata(record)

        status = "COMPLETED" if fid_res.verified else "ACTION_REQUIRED"
        msg = "Ready for seller review (Sahi Hai)." if fid_res.verified else (fid_res.rejection_reason or "Fidelity verification warning.")
        return PipelineExecutionResult(...)
```
- **Line 114:** Intentionally reads back from `ingest_res.original_path` (the vault copy) so processing operates on the exact archived bytes matching `original_hash`.
- **Lines 127–139:** Early exit returns `"ACTION_REQUIRED"` on QA failure *unless* `force=True` (used by studio/gallery bridge & golden dataset generator).
- **Line 142:** Modulo indexing (`worker_id % len(self.segmenters)`) selects the assigned GPU worker.
- **Lines 165–173:** Lossless PNG for `mask`/`cutout`; lossy WebP (`92` hero, `85` thumb) for fast mobile downloads over 3G/4G.
- **Lines 211–213:** Notice even when `fid_res.verified` is `False`, the derived assets are **already saved** on disk (so an engineer can inspect why it failed!), and `status` becomes `"ACTION_REQUIRED"`.

#### `process_batch()` — Multi-Angle Parallel Execution
```python
# Lines 237–260
    def process_batch(self, image_paths: List[Path], product_id=None, force=False) -> List[PipelineExecutionResult]:
        product_id = product_id or f"prod_{int(time.time())}"
        results: List[PipelineExecutionResult] = []
        
        num_workers = max(1, len(self.segmenters))
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_to_idx = {
                executor.submit(self.process_single, path, product_id, idx, force): idx
                for idx, path in enumerate(image_paths)
            }
            for future in concurrent.futures.as_completed(future_to_idx):
                res = future.result()
                results.append(res)
                
        return sorted(results, key=lambda r: r.asset_id)
```
- **Line 244:** Uses timestamp-based fallback ID `prod_{int(time.time())}` (collision-prone within 1 second—unlike Stage A's UUID!).
- **Lines 247–256:** Caps thread count at `len(self.segmenters)` (default `1` on single-GPU System 1), avoiding concurrent GPU contention on the same `BiRefNetSegmenter` model!
- **Line 259:** Sorts by random UUID `asset_id`, which scrambles the caller's original angle order (`[front, back, side]`).

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Single Clear Product Photo (`force=False`)
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `102` | `stage_a.process(...)` | `valid=True`, vault file written | Passed format/size/dim gates |
| 2 | `114` | `cv2.imread(original_path)` | `(H, W, 3) uint8` | Decodes exact hashed vault copy |
| 3 | `127` | `stage_b.evaluate(...)` | `passed=True, code="OK"` | Clear, well-lit, well-framed |
| 4 | `143` | `segmenter.segment(...)` | `mask`, `cutout`, `bbox`, `gpu_latency` | Runs on `cuda:0` |
| 5 | `147–156` | Stages F → G → H | `polished`, `1200×1200`, `verified=True` | Deterministic polish + contact shadow |
| 6 | `169–209` | Save 4 images + JSON metadata | Returns `status="COMPLETED"` | Ready for Flutter preview & System 2 |

#### Failure / Edge Path — Blurry Photo With `force=False` vs `force=True`
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `127–136` | Blurry shot, `force=False` | Returns `ACTION_REQUIRED`, `gpu_latency=0.0`, no mask/webp saved | Saves GPU compute |
| 2 | `127–139` | Same shot, `force=True` | Logs advisory, runs Stages C–H anyway | Used by gallery batch & golden eval prep |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`CONFIG`), `L1.3` (`DEVICE_MGR`), `L1.5` (`ProductMasterManager`), `L2.1`–`L2.7` (all Stages A, B, C/D, D-SAM2, F, G, H). *(Package re-export: `pipeline/__init__.py`.)*
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.2`–`L6.4` (`api/server.py`), `L6.8` (`benchmark_runner.py`), `L6.9` (`prepare_system2_golden.py`), `L6.15` (`kaggle/run_kaggle.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Single-worker default (`gpu_ids=[0]`) vs Dual-T4 System 1 (`[0, 1]`):* Sharing `cuda:1` with Gemma 4 12B risks sudden CUDA OOM crashes during peak uploads; hard physical GPU partitioning isolates System 1 latency from System 2 LLM generation.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Missing `Tuple` import (line 50):** Saved only by `from __future__ import annotations`; runtime annotation inspection crashes. Also unused `np` import (line 16).
  2. **`process_batch()` returns results sorted by random UUID `asset_id` (line 259):** Loses input angle ordering (`front`, `back`, `detail`) even though `future_to_idx` already tracked `idx`!
  3. **Timestamp fallback ID collision (line 244):** `prod_{int(time.time())}` collides if two batch calls arrive in the same second.
  4. **No error isolation in `process_batch()` (line 256):** One crashing future aborts the entire batch at `future.result()`.
  5. **WebP written *after* Stage H:** Fidelity check doesn't catch compression artifacts introduced by `IMWRITE_WEBP_QUALITY=92`.
  6. **Zero `try/finally` or `cv2.imwrite` return-value check:** OpenCV's `cv2.imwrite` returns `False` on disk-full instead of raising!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is `ThreadPoolExecutor(max_workers=len(self.segmenters))` safe for `BiRefNetSegmenter`, and when would it break?"*
     **A:** With `max_workers=1`, only one thread calls `segment()` at a time. With `max_workers=2` and 2 GPUs, each thread gets a distinct `segmenter[idx]` pinned to a distinct GPU (`cuda:0` vs `cuda:1`). It breaks if *two* threads (e.g., two concurrent HTTP requests via FastAPI's `api/server.py` executor!) hit `segmenters[0]` simultaneously without a lock.
  2. **Q:** *"Why store `original/` as immutable in Stage A before running Stage B, yet return early without saving `metadata.json` when Stage B rejects?"*
     **A:** Archiving raw uploads lets you audit why sellers got rejected and tune Stage B thresholds on real failures later—though not persisting a rejected `metadata.json` record is an observability gap worth fixing.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `python3 -c "import typing; from pipeline.orchestrator import PipelineExecutionResult; print(typing.get_type_hints(PipelineExecutionResult))"` and watch it crash with `NameError: name 'Tuple' is not defined`!
- **Rebuild-From-Scratch Target:** Rewrite `process_batch()` (Lines 237–260) to: (a) use UUID for fallback `product_id`, (b) preserve exact input order via `idx`, and (c) catch per-image exceptions into `PipelineExecutionResult(status="FAILED")` so one bad photo never kills a 5-photo batch.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `System1Pipeline.__init__` default `gpu_ids` to `[0]` instead of `[0, 1]` on a dual-T4 machine?
   <details><summary>Reveal Answer</summary>It isolates System 1 (`BiRefNet` + later `SigLIP`) onto `cuda:0`, reserving `cuda:1` exclusively for System 2's Gemma 4 12B QAT model to prevent VRAM contention and CUDA OOMs.</details>
2. **Code-Trace:** In `process_batch([front, side, back])`, what order are results returned in?
   <details><summary>Reveal Answer</summary>Alphabetical order by random `asset_id` UUID (line 259)—NOT `[front, side, back]`!</details>
3. **Production Failure:** Disk space runs out right at line 171 (`cv2.imwrite(str(market_dest), ...)`). Does `process_single` raise an exception?
   <details><summary>Reveal Answer</summary>No! `cv2.imwrite` silently returns `False` instead of raising an `IOError`, so `process_single` falsely returns `status="COMPLETED"` pointing to a missing/corrupt WebP path.</details>

---
### v3.1 Surgical Code Sync (`pipeline/orchestrator.py`, Lines 50–302)

```python
# Lines 52-58 (honest defaults + optional segmentation metrics)
    model_name: str = "unknown"
    model_version: str = "unknown"
    delta_e00: float = 0.0
    boundary_f1: Optional[float] = None
    mask_iou: Optional[float] = None
    segmentation_evaluated: bool = False
    metric_note: Optional[str] = None

# Lines 172-196 (check every cv2.imwrite return value!)
        wrote_ok = [
            ("mask", cv2.imwrite(str(mask_dest), seg_res.mask)),
            ("cutout", cv2.imwrite(str(cutout_dest), polish_res.polished_cutout)),
            ("marketplace", cv2.imwrite(str(market_dest), render_res.marketplace_image, [cv2.IMWRITE_WEBP_QUALITY, 92])),
            ("thumbnail", cv2.imwrite(str(thumb_dest), render_res.thumbnail_image, [cv2.IMWRITE_WEBP_QUALITY, 85])),
        ]
        failed_writes = [name for name, ok in wrote_ok if not ok]
        if failed_writes:
            return PipelineExecutionResult(..., status="FAILED", quality_code="WRITE_ERROR", ...)
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Failed `cv2.imwrite` calls now return `status="FAILED"`, `quality_code="WRITE_ERROR"` instead of silently returning `COMPLETED`.
- **FIXED:** `process_batch` (`lines 268–302`) uses UUID fallback for missing `product_id`, preserves input order (`ordered_results[idx]`), and isolates per-image exceptions cleanly.
- **FIXED:** Propagates `mask_iou`, `segmentation_evaluated`, and `metric_note` through both `ProcessingAssetRecord` and `PipelineExecutionResult`.

