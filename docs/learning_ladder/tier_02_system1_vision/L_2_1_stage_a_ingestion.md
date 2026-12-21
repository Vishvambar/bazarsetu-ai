# Level 2.1 — Stage A: Image Ingestion & Validation (`pipeline/stage_a_ingestion.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 2.1 — Stage A: Image Ingestion & Validation`
- **Strict Prerequisites:** `L1.4` (`safe_path_segment`, `resolve_within_base`), `L1.5` (`ProductMasterManager.store_original`)
- **Exact Source Scope:** `pipeline/stage_a_ingestion.py` (`Lines 1–109` — `ALLOWED_EXTENSIONS`, `MIN_FILE_SIZE_BYTES`, `MAX_FILE_SIZE_BYTES`, `MIN_DIMENSION`, `IngestionResult`, `IngestionStage`)
- **What You Will Own After This Level:**
  1. Trace every gatekeeping validation applied to raw smartphone photos *before* any OpenCV or GPU code touches them.
  2. Understand why PIL lazy header inspection (`Image.open`) is safe and fast compared to eager full-image decoding.
  3. Catch real edge cases in Stage A (stale error string, zero check for truncated pixels/EXIF orientation, spoofed extensions).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Stage A is the **receiving dock at the photo studio**. When an artisan drops off a smartphone photo of a terracotta pot, the dock clerk checks five basic things before handing it to the photographers:
1. Does the parcel actually exist on the table?
2. Is it a photo format we accept (`.jpg`, `.jpeg`, `.png`, `.webp`)?
3. Is it neither a suspiciously tiny broken file (`< 2 KB`) nor a giant bomb (`> 35 MB`)?
4. When we peek at the label (`Image.open`), is it readable and at least `256 × 256` pixels?
5. Lock the untouched original copy in the vault (`store_original`) with a unique ID and SHA-256 receipt.

If Stage A didn't exist, corrupt JPEGs, PDFs renamed to `.jpg`, or `64×64` thumbnails would crash OpenCV or waste Tesla T4 GPU cycles downstream.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`uuid.uuid4().hex[:12]`:** Generates a random 128-bit UUID, encodes it as 32 hex characters, and slices the first 12 (48 bits = ~281 trillion values). Great for compact asset IDs (`asset_a1b2c3d4e5f6`) and product IDs (`prod_a1b2c3d4e5`).
- **Lazy Decoding with Pillow (`with Image.open(source_path) as img:`):** `Image.open()` reads only the **image header** (format, `width`, `height`), NOT the full pixel matrix! The `with` context manager ensures the OS file descriptor closes immediately even if validation fails.
- **Result Object vs Raising Exceptions:** Stage A returns an `IngestionResult(valid=False, error_message=...)` instead of raising an exception. This makes batch loops and orchestrator control flow explicit and keeps failures structured.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Input:** `source_image_path: Path`, `product_id: Optional[str] = None` (auto-generates `prod_<10 hex>` if omitted).
- **Constants:**
  - `ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}`
  - `MIN_FILE_SIZE_BYTES = 2 * 1024` (`2048` bytes = 2 KB)
  - `MAX_FILE_SIZE_BYTES = 35 * 1024 * 1024` (`36,700,160` bytes = 35 MB)
  - `MIN_DIMENSION = 256` (pixels, checked on both width and height)
- **Output (`IngestionResult`):** `asset_id`, `product_id`, `original_path: Path`, `original_hash: str` (SHA-256 or `""`), `width: int`, `height: int`, `format: str`, `valid: bool`, `error_message: Optional[str]`.
- **Disk Side Effect (only when `valid=True`):** Copies raw file to `storage/products/{product_id}/original/{asset_id}_original{ext}` with `chmod 0o444`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Constants & Result Dataclass
```python
# Lines 1–32
from __future__ import annotations
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image

from core.product_master import ProductMasterManager

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_FILE_SIZE_BYTES = 2 * 1024        # 2 KB (lowered to support highly compressed WebP/JPEGs)
MAX_FILE_SIZE_BYTES = 35 * 1024 * 1024 # 35 MB
MIN_DIMENSION = 256                   # Minimum resolution

@dataclass
class IngestionResult:
    asset_id: str
    product_id: str
    original_path: Path
    original_hash: str
    width: int
    height: int
    format: str
    valid: bool
    error_message: Optional[str] = None
```
- **Lines 16–19:** Guardrail thresholds. Notice line 17 comment explains `MIN_FILE_SIZE_BYTES` was lowered to `2 KB` for compressed WebP/JPEGs—but the error message below wasn't updated!
- **Lines 21–31:** Uniform return contract carrying dimensions, detected PIL format, vault path, SHA-256 hash, and validity flag.

#### Validation Gates (`IngestionStage.process`)
```python
# Lines 33–83
class IngestionStage:
    def __init__(self, master_manager: ProductMasterManager):
        self.master_manager = master_manager

    def process(self, source_image_path: Path, product_id: Optional[str] = None) -> IngestionResult:
        source_path = Path(source_image_path)
        product_id = product_id or f"prod_{uuid.uuid4().hex[:10]}"
        asset_id = f"asset_{uuid.uuid4().hex[:12]}"

        if not source_path.exists():
            return IngestionResult(
                asset_id=asset_id, product_id=product_id, original_path=source_path,
                original_hash="", width=0, height=0, format="", valid=False,
                error_message=f"Source file does not exist: {source_path}"
            )

        # Check file extension
        ext = source_path.suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            return IngestionResult(
                asset_id=asset_id, product_id=product_id, original_path=source_path,
                original_hash="", width=0, height=0, format="", valid=False,
                error_message=f"Unsupported format '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )

        # Check file size
        file_size = source_path.stat().st_size
        if file_size < MIN_FILE_SIZE_BYTES or file_size > MAX_FILE_SIZE_BYTES:
            return IngestionResult(
                asset_id=asset_id, product_id=product_id, original_path=source_path,
                original_hash="", width=0, height=0, format="", valid=False,
                error_message=f"File size {file_size / 1024:.1f} KB outside limits (20KB - 30MB)"
            )

        # Validate with PIL
        try:
            with Image.open(source_path) as img:
                w, h = img.size
                img_format = img.format or ext.replace(".", "").upper()
                if w < MIN_DIMENSION or h < MIN_DIMENSION:
                    return IngestionResult(
                        asset_id=asset_id, product_id=product_id, original_path=source_path,
                        original_hash="", width=w, height=h, format=img_format, valid=False,
                        error_message=f"Resolution {w}x{h} is below minimum {MIN_DIMENSION}x{MIN_DIMENSION}"
                    )
        except Exception as e:
            return IngestionResult(
                asset_id=asset_id, product_id=product_id, original_path=source_path,
                original_hash="", width=0, height=0, format="", valid=False,
                error_message=f"Corrupt or unreadable image file: {e}"
            )
```
- **Lines 39–40:** Generates `product_id` if falsy (`None` or `""`) and always generates a fresh `asset_id`.
- **Lines 42–47:** Gate 1 — existence check (nothing written to `ProductMaster`).
- **Lines 49–55:** Gate 2 — case-insensitive extension check (`.JPG` → `.jpg`).
- **Lines 57–64:** Gate 3 — file size bounds (`2 KB <= size <= 35 MB`). **Bug spotted on line 63:** error string hardcodes `(20KB - 30MB)` instead of deriving from constants!
- **Lines 66–82:** Gate 4 — PIL header read + `w >= 256` and `h >= 256`. Any PIL error (e.g., `UnidentifiedImageError`, `DecompressionBombError`) is caught by `except Exception as e`.

#### Immutable Archival & Return
```python
# Lines 84–99
        # Store in immutable Product Master original/
        dest_path, file_hash = self.master_manager.store_original(product_id, source_path, asset_id)

        return IngestionResult(
            asset_id=asset_id,
            product_id=product_id,
            original_path=dest_path,
            original_hash=file_hash,
            width=w,
            height=h,
            format=img_format,
            valid=True,
            error_message=None
        )
```
- **Line 85:** Only reached if *all 4 gates pass*—ensuring invalid garbage never pollutes `products/{product_id}/original/`.
- **Lines 87–98:** Returns populated `IngestionResult(valid=True)` pointing to the locked vault copy.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Valid 4000×3000 Smartphone JPEG of a Brass Diya
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `39–40` | ID assignment | `product_id="prod_diya01"`, `asset_id="asset_3f8a..."` | Caller provided `product_id`; UUID minted for asset |
| 2 | `42, 50, 58` | Gates 1–3 | Exists=True, `ext=".jpg"`, `size=2,400,000` bytes | Within 2 KB – 35 MB |
| 3 | `68–71` | `Image.open(...)` | `w=4000, h=3000, img_format="JPEG"` | Both ≥ 256 px |
| 4 | `85` | `master_manager.store_original(...)` | Writes `.../original/asset_3f8a..._original.jpg` (`0o444`), returns SHA-256 | Immutable copy secured |
| 5 | `87–98` | Return `IngestionResult` | `valid=True, error_message=None` | Ready for Stage B |

#### Failure Path — Tiny 1.5 KB Corrupt/Small WebP & Low-Res 225×225 Thumbnail
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `59–64` | `file_size = 1536` bytes | `valid=False`, `"File size 1.5 KB outside limits (20KB - 30MB)"` | Fails `2 * 1024` check; misleading stale string |
| 2 | `71–76` | `Image.open` on `225×225` PNG | `valid=False`, `"Resolution 225x225 is below minimum 256x256"` | Fails `MIN_DIMENSION` (why `prepare_system2_golden.py` upscales legacy images!) |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.5` (`ProductMasterManager.store_original`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.8` (`orchestrator.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Constructor injection (`master_manager`) vs creating `ProductMasterManager` inside Stage A:* Allows unit tests and the orchestrator to share one storage manager cleanly.
  - *Header-only `Image.open` vs full `cv2.imread`:* Avoids allocating a 36 MB uncompressed float/uint8 buffer for rejected files (4000×3000×3 bytes).
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Stale error message on line 63:** Says `(20KB - 30MB)` while actual constants are `2 KB` and `35 MB`.
  2. **Header-only check misses truncated image bodies:** `Image.open()` does NOT detect a JPEG missing its second half of bytes; `img.verify()` or full decode would catch it.
  3. **No EXIF orientation handling:** Smartphone portrait photos often store landscape pixels + EXIF `Orientation=6` tag. `cv2.imread` later reads raw pixels (wait—modern OpenCV 4.x usually applies EXIF, whereas older versions/flags vary; explicitly noting `ImageOps.exif_transpose` is safer).
  4. **Unused `os`, `Tuple` imports** (lines 7, 11) and non-deterministic `', '.join(ALLOWED_EXTENSIONS)` set order in error message (line 54).
  5. **No content-type / extension match:** A valid PNG renamed to `.jpg` passes Gate 2 and Gate 4 with `img_format="PNG"` stored under `_original.jpg`.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is validating `width * height` before decoding pixels important for DoS defense?"*
     **A:** A 20 KB PNG "decompression bomb" can claim `20000 × 20000` pixels (1.2 GB uncompressed RGB), OOM-killing the worker when decoded. Inspecting header dimensions first (and keeping Pillow's `MAX_IMAGE_PIXELS` protection enabled) stops the attack in microseconds.
  2. **Q:** *"What fails if `product_id` contains `../` when calling `IngestionStage.process()`?"*
     **A:** Lines 42–82 don't sanitize `product_id`, so it reaches line 85 (`store_original`), where `init_bundle` → `resolve_within_base` → `safe_path_segment` raises `ValueError`. Ideally Stage A would catch that `ValueError` and return `IngestionResult(valid=False)`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Create a 5 KB file containing `"hello world" * 400` named `fake.jpg` and pass it to `IngestionStage.process()`. Trace lines 42 → 50 → 59 → 68 → 77 and inspect the returned `IngestionResult.error_message`. Then test a real 200×200 PNG to confirm Gate 4.
- **Rebuild-From-Scratch Target:** Rewrite `IngestionStage.process()` (Lines 37–98) from scratch adding: (a) dynamic limit formatting in the size error string, (b) `sorted(ALLOWED_EXTENSIONS)`, and (c) catching `ValueError` from `store_original`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does Stage A save the untouched file to `original/` *after* the 4 validation checks instead of before?
   <details><summary>Reveal Answer</summary>So corrupt, oversized, or non-image uploads never consume disk space or trigger `chmod 444` locks inside `products/{product_id}/original/`.</details>
2. **Code-Trace:** A valid 5 KB compressed WebP (`512×512`) is uploaded, and another 1 KB WebP is uploaded. What happens to each?
   <details><summary>Reveal Answer</summary>The 5 KB WebP passes (≥ 2 KB). The 1 KB WebP fails Gate 3 with the stale message `"File size 1.0 KB outside limits (20KB - 30MB)"`.</details>
3. **Production Failure:** A seller uploads a JPEG that has a valid header (`3000×2000`) but got truncated halfway over a flaky 3G connection. Does Stage A catch it?
   <details><summary>Reveal Answer</summary>No—`Image.open()` only parses the header metadata without decoding the pixel stream. The truncated file gets archived in `original/` and only fails later when `cv2.imread` or decoding runs.</details>

---
### v3.1 Surgical Code Sync (`pipeline/stage_a_ingestion.py`, Lines 50–97)

```python
# Lines 52-57
                error_message=f"Unsupported format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
# Lines 64-67
                error_message=(
                    f"File size {file_size / 1024:.1f} KB outside limits "
                    f"({MIN_FILE_SIZE_BYTES // 1024}KB - {MAX_FILE_SIZE_BYTES // (1024 * 1024)}MB)"
                )
# Lines 89-96
        try:
            dest_path, file_hash = self.master_manager.store_original(product_id, source_path, asset_id)
        except ValueError as e:
            return IngestionResult(
                asset_id=asset_id, product_id=product_id, original_path=source_path,
                original_hash="", width=w, height=h, format=img_format, valid=False,
                error_message=str(e)
            )
```

#### Updated Branch & Exception Matrix (Patched Lines)
| Line(s) | Condition / Exception | Trigger Input | Exact Action / Fallback |
|---|---|---|---|
| 55 | Unsupported extension | `photo.bmp` | Deterministic sorted list in message (`valid=False`) |
| 60–68 | File size out of bounds | `1 KB` or `40 MB` | Dynamic message from `MIN_FILE_SIZE_BYTES` / `MAX_FILE_SIZE_BYTES` |
| 91–96 | `ValueError` from `store_original` | Unsafe `product_id` (`"../evil"`) | Returns `IngestionResult(valid=False, error_message=str(e))` instead of crashing caller |

