# Level 1.4 — Product Master Part A: Path Security & Audit Records (`core/product_master.py`, Lines 1–85)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 1.4 — Product Master Part A: Path Security & Audit Records`
- **Strict Prerequisites:** `L1.1` (Python stdlib, security/env fundamentals)
- **Exact Source Scope:** `core/product_master.py` Part A (`Lines 1–90` — `safe_path_segment`, `resolve_within_base`, `QualityMetricsRecord`, `FidelityMetricsRecord`, `ProcessingAssetRecord`)
- **What You Will Own After This Level:**
  1. Defend against **Path Traversal (`CWE-22`)** attacks and symlink escapes using allowlist validation + canonical containment checks (`realpath` + `normpath` + `startswith(base + os.sep)`).
  2. Understand why `_SAFE_CHAR_MAP` reconstruction exists (static-analysis / CodeQL taint sanitization).
  3. Trace the exact audit record schema saved for every processed product image in System 1.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Imagine a bank vault holding individual safety deposit boxes—one box per artisan product (`products/{product_id}/`). Anyone walking up to the teller desk hands over a box label like `"prod_123"`. What if an attacker hands over `"../../etc/passwd"` or a symlink pointing outside the vault?

Part A of `product_master.py` is the **security guard at the vault door** (`safe_path_segment` + `resolve_within_base`) plus the **blank receipt template** (`ProcessingAssetRecord`) that records every check performed on a product photo. Without Part A, a malicious `product_id` or `asset_id` in an HTTP upload could overwrite server source files or read secret `.env` keys!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Path Traversal (`../`):** If code blindly runs `Path("/storage/products") / user_input` and `user_input == "../../.env"`, the joined path escapes the storage directory completely.
- **Prefix Collision Trap:** Checking `fullpath.startswith(base_str)` WITHOUT a trailing slash is buggy! `/storage/products_evil` starts with `/storage/products`. Always check `fullpath.startswith(base_str + os.sep)` (or equality `fullpath == base_str`).
- **`os.path.abspath` vs `os.path.normpath` vs `os.path.realpath`:**
  - `abspath`: prepends `cwd` if relative.
  - `normpath`: collapses `a/b/../c` → `a/c` lexically (does *not* follow symlinks).
  - `realpath`: resolves *both* `..` and **symbolic links** on disk. Calling it ensures a symlink planted inside `products/` cannot point to `/etc/passwd`.
- **Null-Byte Injection (`\x00`):** Classic attack string like `"prod_1\x00.jpg"` that truncates C-backed OS path APIs; rejected explicitly.
- **CodeQL Taint Tracking:** Static security scanners mark user strings as *tainted*. Rebuilding the string character-by-character from a safe dictionary (`"".join(_SAFE_CHAR_MAP[ch] for ch in cleaned)`) breaks taint propagation so CodeQL mathematically proves only allowlisted characters survive.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `safe_path_segment(value: str, label: str = "identifier") -> str`
  - Input: arbitrary untrusted string (raises `ValueError` if not `str`, empty, `.`, `..`, contains `/`, `\`, `\x00`, or non-`[A-Za-z0-9._-]`).
  - Output: sanitized single-segment `str`.
- `resolve_within_base(base_dir: Path, *parts: str) -> Path`
  - Input: trusted `base_dir: Path`, 0 or more untrusted segment strings.
  - Output: canonical resolved `Path` strictly equal to or inside `base_dir` (raises `ValueError` on escape).
- **Dataclasses:**
  - `QualityMetricsRecord`: 6 fields (`sharpness_variance`, `mean_luminance`, `product_coverage_ratio`, `edge_margin_px`, `quality_code`, `passed`).
  - `FidelityMetricsRecord`: 4 fields (`delta_e00`, `boundary_f1`, `mask_iou`, `verified`).
  - `ProcessingAssetRecord`: 13 fields composing the two nested records + provenance, latencies, `file_paths: Dict[str, str]`, `bounding_box: Tuple[int, int, int, int]`, and `seller_approval_status`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Imports & Allowlist Definitions
```python
# Lines 1–23
"""
BazarSetu V3.0 - Immutable Product Master (Stage E)
Manages the write-protected asset bundle and audit metadata.
"""

from __future__ import annotations
import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("BazarSetu.ProductMaster")

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_EXT_RE = re.compile(r"^\.[a-z0-9]{1,8}$")
_SAFE_CHAR_MAP = {c: c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"}
```
- **Lines 20–21:** Precompiled regexes. `_SAFE_SEGMENT_RE` allows only ASCII letters, digits, dot, underscore, and hyphen. `_SAFE_EXT_RE` restricts extensions to a leading dot plus 1–8 lowercase alphanumeric chars (blocking `.jpg/../../x`).
- **Line 22:** Identity map used to rebuild untainted strings from allowlisted characters.

#### `safe_path_segment` — Single-Segment Validator
```python
# Lines 25–39
def safe_path_segment(value: str, label: str = "identifier") -> str:
    """Validate a single path segment so it cannot contain separators or traversal tokens."""
    if not isinstance(value, str):
        raise ValueError(f"Invalid {label}: expected string.")
    cleaned = value.strip()
    if (
        not cleaned
        or cleaned in (".", "..")
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or not _SAFE_SEGMENT_RE.fullmatch(cleaned)
    ):
        raise ValueError(f"Unsafe {label}: {value!r}")
    return "".join(_SAFE_CHAR_MAP[ch] for ch in cleaned)
```
- **Lines 27–28:** Rejects non-string inputs cleanly with `ValueError` instead of crashing later with `AttributeError` on `.strip()`.
- **Line 29:** Trims surrounding whitespace so `"  prod_1 "` normalizes to `"prod_1"`, and `"   "` becomes `""` (rejected by `not cleaned`).
- **Lines 30–38:** Defense-in-depth checks: empty, `.` / `..`, POSIX separator `/`, Windows separator `\`, null byte `\x00`, and `fullmatch` (unlike `match`, refuses a trailing newline `\n`!). Any failure raises `ValueError` quoting the rejected value.
- **Line 39:** Reconstructs a fresh string containing only keys from `_SAFE_CHAR_MAP` (guaranteed safe because line 36 passed).

#### `resolve_within_base` — Canonical Containment Enforcer
```python
# Lines 42–52
def resolve_within_base(base_dir: Path, *parts: str) -> Path:
    """Join validated path segments under [base_dir] and enforce containment."""
    base_str = os.path.realpath(os.path.abspath(str(base_dir)))
    safe_parts = [safe_path_segment(part, f"path_segment[{idx}]") for idx, part in enumerate(parts)]
    fullpath = os.path.normpath(os.path.join(base_str, *safe_parts))
    if fullpath != base_str and not fullpath.startswith(base_str + os.sep):
        raise ValueError(f"Path traversal blocked: {fullpath} escapes {base_str}")
    real_target = os.path.realpath(fullpath)
    if real_target != base_str and not real_target.startswith(base_str + os.sep):
        raise ValueError(f"Path traversal blocked: {real_target} escapes {base_str}")
    return Path(real_target)
```
- **Line 44:** Canonicalizes `base_dir` (handles macOS `/var` → `/private/var` or relative paths).
- **Line 45:** Validates *every* segment with `safe_path_segment`.
- **Lines 46–48:** First check (lexical): joins and normalizes, blocking escapes and prefix collisions via `+ os.sep`.
- **Lines 49–51:** Second check (filesystem symlink resolution): resolves symlinks with `os.path.realpath` and re-checks containment.
- **Line 52:** Returns a `Path` object pointing to the verified canonical target.

#### Audit Record Dataclasses
```python
# Lines 54–85
@dataclass
class QualityMetricsRecord:
    sharpness_variance: float
    mean_luminance: float
    product_coverage_ratio: float
    edge_margin_px: int
    quality_code: str
    passed: bool

@dataclass
class FidelityMetricsRecord:
    delta_e00: float
    boundary_f1: float
    mask_iou: float
    verified: bool

@dataclass
class ProcessingAssetRecord:
    asset_id: str
    product_id: str
    original_sha256: str
    created_at_iso: str
    model_name: str
    model_version: str
    gpu_inference_latency_ms: float
    total_processing_latency_ms: float
    quality_metrics: QualityMetricsRecord
    fidelity_metrics: FidelityMetricsRecord
    file_paths: Dict[str, str] = field(default_factory=dict)
    bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    seller_approval_status: str = "PENDING_SELLER_REVIEW"
```
- **Lines 54–68:** Flat structured snapshots of Stage B QA metrics and Stage H fidelity metrics—serialized to JSON via `dataclasses.asdict()` in Part B.
- **Lines 70–84:** Master provenance record tying `asset_id` ↔ `product_id` ↔ `original_sha256` hash ↔ model version (`BiRefNet-HR` / `epoch_244_fp16`) ↔ GPU/total latency ↔ paths ↔ bounding box `(x, y, w, h)` ↔ seller approval state (`PENDING_SELLER_REVIEW`).

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Valid Product Bundle Lookup
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `42` | `resolve_within_base(Path("/data/products"), "prod_abc123")` | Entry | Standard generated product ID |
| 2 | `44` | `base_str` | `"/data/products"` | Canonical base path |
| 3 | `45` → `29–39` | `safe_path_segment("prod_abc123")` | `"prod_abc123"` | Passes regex & rebuilt via `_SAFE_CHAR_MAP` |
| 4 | `46–48` | `fullpath` | `"/data/products/prod_abc123"` | Starts with `"/data/products/"` |
| 5 | `49–52` | `real_target` | `Path("/data/products/prod_abc123")` | No symlink escape; returned |

#### Failure Path — Traversal Attack & Symlink Escape
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `25` | `safe_path_segment("../../etc/passwd")` | Raises `ValueError: Unsafe identifier: '../../etc/passwd'` | Blocked by `"/" in cleaned` and regex |
| 2 | `25` | `safe_path_segment("..")` | Raises `ValueError` | Explicitly blocked by `cleaned in (".", "..")` |
| 3 | `25` | `safe_path_segment("prod_1\n")` | `cleaned = "prod_1"` (stripped!) | Note: `.strip()` removes trailing `\n`, so `"prod_1\n"` becomes `"prod_1"`! |
| 4 | `49–51` | Symlink `products/link_evil -> /etc` | Raises `ValueError: Path traversal blocked: /etc escapes .../products` | Passes `safe_path_segment`, caught by `os.path.realpath` check |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1` (Python stdlib only — zero internal imports).
- **Who Uses This Brick Next (Forward Pointer Only):** `L1.5` (`ProductMasterManager`), `L3.6`–`L3.7` (`visual_search.py`), `L4.8` (`system3/engine.py`), `L5.4`–`L5.5` (`system4`), `L6.2`–`L6.6` (`api/server.py`), `L6.12` (`test_product_master_security.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Allowlist regex (`^[A-Za-z0-9._-]+$`) vs blocklist (`if ".." in s`):* Blocklists always miss encodings, Windows backslashes, or edge cases. Allowlists declare the exact legal alphabet.
  - *Dataclasses vs Pydantic here:* Keeps `core/` zero-dependency (stdlib only) so storage helpers stay lightweight and reusable anywhere.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Unicode / Devanagari product IDs rejected:** `_SAFE_SEGMENT_RE` rejects spaces or Hindi characters (`ValueError`). That's good for URL-safe IDs, but callers must ensure IDs are ASCII slugs.
  2. **Leading-dot hidden files allowed:** `".env"` and `".hidden"` match `^[A-Za-z0-9._-]+$` and are not `"."` or `".."`, so `safe_path_segment(".env")` *succeeds*!
  3. **No max length cap:** A 10,000-character alphanumeric string passes `safe_path_segment` and only fails at the OS level with `OSError: [Errno 36] File name too long`.
  4. **Unused imports:** `List`, `datetime`, `timezone` (lines 14, 16) are imported but never used in `product_master.py`.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why isn't `fullpath.startswith(base_str)` safe by itself?"*
     **A:** Sibling-prefix collision: if `base_str` is `/app/storage/products` and `fullpath` resolves to `/app/storage/products_backup/secret`, `startswith(base_str)` returns `True`! Appending `+ os.sep` closes that bypass, and checking `os.path.realpath` closes symlink escapes.
  2. **Q:** *"Why use `re.fullmatch` instead of `re.match` in path validation?"*
     **A:** `re.match(r"^[A-Za-z0-9._-]+$", "abc\n")` actually succeeds in Python because `$` matches right before a trailing newline! `fullmatch` (combined with `.strip()`) prevents partial-match surprises.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Create a temporary symlink `ln -s /tmp /tmp/test_base/escape` and call `resolve_within_base(Path("/tmp/test_base"), "escape")`. Watch line 50 raise `ValueError` even though `"escape"` passed `safe_path_segment`. Then test `safe_path_segment(".env")` and observe it returning `".env"`.
- **Rebuild-From-Scratch Target:** Delete and rewrite `resolve_within_base` (11 lines) from memory—making sure you include both lexical normalization, `realpath` symlink check, `+ os.sep` collision guard, and a max-length check (`<= 128` chars).

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does line 39 rebuild the string with `"".join(_SAFE_CHAR_MAP[ch] for ch in cleaned)` even though regex validation already passed?
   <details><summary>Reveal Answer</summary>It satisfies static taint analyzers like CodeQL by constructing a brand-new string solely from constant trusted characters, proving mathematically that no tainted input characters survive into filesystem APIs.</details>
2. **Code-Trace:** What happens if you pass `resolve_within_base(Path("/tmp/products"), "valid_id", "..")`?
   <details><summary>Reveal Answer</summary>`safe_path_segment("..")` raises `ValueError: Unsafe path_segment[1]: '..'` at line 38 before `os.path.join` is ever reached.</details>
3. **Production Failure:** A mobile client accidentally sends a `product_id` of `"diya" * 100` (400 chars). Does `safe_path_segment` stop it, and what fails instead?
   <details><summary>Reveal Answer</summary>No—there is no length cap, so it passes validation and later triggers `OSError: File name too long` during `mkdir()` (Linux `NAME_MAX` is 255 bytes), returning an unhandled HTTP 500 instead of a clean HTTP 400.</details>

---
### v3.1 Surgical Code Sync (`core/product_master.py`, Lines 25–74)

```python
# Lines 25-41
def safe_path_segment(value: str, label: str = "identifier") -> str:
    cleaned = value.strip()
    if (
        not cleaned
        or len(cleaned) > 128
        or cleaned in (".", "..")
        or cleaned.startswith(".")
        or "/" in cleaned
        or "\" in cleaned
        or "\x00" in cleaned
        or not _SAFE_SEGMENT_RE.fullmatch(cleaned)
    ):
        raise ValueError(f"Unsafe {label}: {value!r}")
    return "".join(_SAFE_CHAR_MAP[ch] for ch in cleaned)

# Lines 65-73
@dataclass
class FidelityMetricsRecord:
    delta_e00: float
    boundary_f1: Optional[float]
    mask_iou: Optional[float]
    verified: bool
    segmentation_evaluated: bool = False
    metric_note: Optional[str] = None
    record_schema_version: str = "v3.1"
```

#### Updated Branch & Exception Matrix (Patched Lines)
| Line(s) | Condition / Exception | Trigger Input | Exact Action / Fallback |
|---|---|---|---|
| 32 | `len(cleaned) > 128` | 200-char `product_id` | Raises `ValueError("Unsafe product_id: ...")` |
| 34 | `cleaned.startswith(".")` | `".env"`, `".hidden"` | Raises `ValueError` (blocks dotfiles) |
| 68–73 | Missing ref mask record | `boundary_f1=None, mask_iou=None` | Persists `segmentation_evaluated=False`, `record_schema_version="v3.1"` |

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Dotfile names like `.env` and overly long path segments (`> 128` chars) are now blocked in `safe_path_segment`.
- **FIXED:** `FidelityMetricsRecord` no longer forces fake floats when ground-truth masks are absent.
- **STILL PRESENT:** `safe_path_segment` permits single trailing dots (e.g., `foo.`) on platforms where Windows strips them.

