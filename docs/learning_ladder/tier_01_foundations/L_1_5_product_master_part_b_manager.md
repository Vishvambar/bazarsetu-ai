# Level 1.5 — Product Master Part B: Immutable Storage Manager (`core/product_master.py`, Lines 86–203)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 1.5 — Product Master Part B: Immutable Storage Manager`
- **Strict Prerequisites:** `L1.4` (`safe_path_segment`, `resolve_within_base`, `ProcessingAssetRecord`)
- **Exact Source Scope:** `core/product_master.py` Part B (`Lines 91–209` — `ProductMasterManager`)
- **What You Will Own After This Level:**
  1. Trace the exact on-disk asset bundle layout shared across Systems 1, 2, 3, and 4 (`products/{product_id}/...`).
  2. Explain how `V3.0` enforces **non-destructive immutability** (chunked SHA-256 hashing + `shutil.copy2` + `chmod 0o444`).
  3. Spot real production pitfalls (non-atomic metadata writes, POSIX `chmod 444` bypassed by same-owner/root, audio extension allowlist vs image `_SAFE_EXT_RE`).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Once the security guard (Part A) clears a product ID, **Part B is the warehouse archivist**. For every artisan product, the archivist creates a labelled filing cabinet with 7 drawers:
- `original/` — untouched smartphone photos (stamped **"DO NOT MODIFY"** with `chmod 444` + SHA-256 fingerprint).
- `audio/` — untouched Marathi/Hindi/English voice clips (also locked `chmod 444` + SHA-256).
- `masks/`, `cutouts/`, `marketplace/`, `thumbnails/` — derived images produced by System 1.
- `metadata/` — JSON audit sheets written by Systems 1, 2, 3, and 4.

If a future bug in image enhancement accidentally shifts a saree's color or clips a necklace, the untouched `original/` photo and SHA-256 hash prove what the artisan actually uploaded—and let you reprocess everything safely.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Chunked SHA-256 Streaming (`while chunk := f.read(65536)`):** Uses the Python 3.8+ *walrus operator* (`:=`) to read 64 KB chunks at a time. Computes the exact SHA-256 hash of a 35 MB photo or 25 MB audio file using only 64 KB of RAM instead of loading the entire file into memory.
- **`shutil.copy2` vs `shutil.copy`:** `copy2` copies both file bytes *and* metadata (timestamps/permissions).
- **Octal Permissions (`0o444`):** Linux read-only for owner, group, and others (`r--r--r--`). Prevents accidental in-place `open(path, "w")` overwrites by normal processes. *(Important caveat: root or the file owner can still `unlink` or `chmod` it back!)*
- **`frozenset` for Extension Allowlists:** `_ALLOWED_AUDIO_EXTS = frozenset({".wav", ".m4a", ".ogg", ".mp3"})` gives $O(1)$ membership checks and guarantees nobody mutates the set at runtime.
- **`dataclasses.asdict(record)`:** Recursively converts nested dataclasses (`QualityMetricsRecord`, `FidelityMetricsRecord`) into plain Python `dict`s ready for `json.dump`.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `ProductMasterManager(storage_root: Path)` — creates `<storage_root>/products/` directory.
- `init_bundle(product_id: str) -> Dict[str, Path]` — keys: `"root"`, `"original"`, `"masks"`, `"cutouts"`, `"marketplace"`, `"thumbnails"`, `"audio"`, `"metadata"`.
- `compute_sha256(file_path: Path) -> str` — 64-character lowercase hex digest.
- `store_original(product_id, source_path, asset_id) -> Tuple[Path, str]` — writes `<orig>/{asset_id}_original{ext}` (`0o444`), returns `(dest_path, sha256)`.
- `store_audio(product_id, source_path, clip_id, step_label=None) -> Tuple[Path, str]` — writes `<audio>/{clip_id}[_{step_label}]{ext}` (`0o444`), returns `(dest_path, sha256)`.
- `save_metadata(record: ProcessingAssetRecord) -> Path` — writes `<metadata>/{asset_id}_metadata.json`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Class Setup & Bundle Initialization
```python
# Lines 86–116
class ProductMasterManager:
    """
    Ensures non-destructive storage and enforces directory layout:
    products/{product_id}/
      ├── original/
      ├── masks/
      ├── cutouts/
      ├── marketplace/
      ├── thumbnails/
      └── metadata/
    """
    def __init__(self, storage_root: Path):
        self.storage_root = Path(storage_root).resolve()
        self.products_root = self.storage_root / "products"
        self.products_root.mkdir(parents=True, exist_ok=True)

    def init_bundle(self, product_id: str) -> Dict[str, Path]:
        base = resolve_within_base(self.products_root, product_id)
        dirs = {
            "root": base,
            "original": base / "original",
            "masks": base / "masks",
            "cutouts": base / "cutouts",
            "marketplace": base / "marketplace",
            "thumbnails": base / "thumbnails",
            "audio": base / "audio",
            "metadata": base / "metadata",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs
```
- **Lines 97–100:** Resolves `storage_root` to an absolute canonical path and ensures `products/` exists immediately.
- **Lines 102–116:** Validates `product_id` through `resolve_within_base`, builds all 7 sub-folder paths (note: docstring lines 89–95 omit `audio/`, which was added later for System 3 at line 111!), and idempotently creates them (`exist_ok=True`).

#### Streaming SHA-256 Hasher
```python
# Lines 118–125
    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        norm_path = os.path.normpath(os.path.abspath(str(file_path)))
        h = hashlib.sha256()
        with open(norm_path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()
```
- **Lines 120–125:** Normalizes path, opens in binary mode, hashes in 64 KB chunks to cap RAM usage regardless of file size, and returns the 64-char hex digest.

#### Immutable Original Image Storage
```python
# Lines 127–149
    def store_original(self, product_id: str, source_path: Path, asset_id: str) -> Tuple[Path, str]:
        """Copies original raw image to write-protected original/ dir and returns destination and hash."""
        dirs = self.init_bundle(product_id)
        safe_asset_id = safe_path_segment(asset_id, "asset_id")
        raw_ext = source_path.suffix.lower() if source_path.suffix else ".jpg"
        ext = raw_ext if _SAFE_EXT_RE.fullmatch(raw_ext) else ".jpg"
        orig_base = os.path.realpath(str(dirs["original"]))
        dest_str = os.path.normpath(os.path.join(orig_base, f"{safe_asset_id}_original{ext}"))
        if not dest_str.startswith(orig_base + os.sep):
            raise ValueError(f"Path traversal blocked: {dest_str}")
        dest_path = Path(dest_str)
        src_str = os.path.normpath(os.path.abspath(str(source_path)))

        shutil.copy2(src_str, dest_str)
        # Mark read-only for protection (chmod 444)
        try:
            os.chmod(dest_str, 0o444)
        except Exception as e:
            logger.debug(f"Could not set read-only permission: {e}")

        file_hash = self.compute_sha256(dest_path)
        logger.info(f"Stored immutable original: {dest_path} (SHA-256: {file_hash[:12]}...)")
        return dest_path, file_hash
```
- **Lines 130–132:** Sanitizes `asset_id` and validates extension with `_SAFE_EXT_RE` (silently defaulting weird extensions like `.JPG?foo` or empty suffix to `.jpg`).
- **Lines 133–136:** Repeats the `realpath` + `normpath` + `startswith(base + os.sep)` containment pattern before copying.
- **Lines 140–145:** Copies the raw file and applies `0o444` read-only permissions inside a `try/except` (so filesystems like Windows/FAT or some network mounts don't crash the upload).
- **Lines 147–149:** Hashes the **stored destination copy** (proving what landed on disk) and logs only the first 12 hex characters.

#### Immutable Audio Storage (System 3)
```python
# Lines 151–190
    _ALLOWED_AUDIO_EXTS = frozenset({".wav", ".m4a", ".ogg", ".mp3"})

    def store_audio(
        self,
        product_id: str,
        source_path: Path,
        clip_id: str,
        step_label: Optional[str] = None,
    ) -> Tuple[Path, str]:
        """Copies raw uploaded audio untouched into write-protected audio/ dir and returns destination and SHA-256."""
        dirs = self.init_bundle(product_id)
        safe_clip_id = safe_path_segment(clip_id, "clip_id")
        raw_ext = source_path.suffix.lower() if source_path.suffix else ""
        if raw_ext not in self._ALLOWED_AUDIO_EXTS:
            raise ValueError(
                f"Unsupported audio extension {raw_ext!r}; allowed: {sorted(self._ALLOWED_AUDIO_EXTS)}"
            )
        suffix_part = ""
        if step_label is not None and step_label.strip():
            safe_step = safe_path_segment(step_label.strip(), "step_label")
            suffix_part = f"_{safe_step}"

        audio_base = os.path.realpath(str(dirs["audio"]))
        dest_str = os.path.normpath(
            os.path.join(audio_base, f"{safe_clip_id}{suffix_part}{raw_ext}")
        )
        if not dest_str.startswith(audio_base + os.sep):
            raise ValueError(f"Path traversal blocked: {dest_str}")
        dest_path = Path(dest_str)
        src_str = os.path.normpath(os.path.abspath(str(source_path)))

        shutil.copy2(src_str, dest_str)
        try:
            os.chmod(dest_str, 0o444)
        except Exception as e:
            logger.debug(f"Could not set read-only permission on audio: {e}")

        file_hash = self.compute_sha256(dest_path)
        logger.info(f"Stored immutable audio: {dest_path} (SHA-256: {file_hash[:12]}...)")
        return dest_path, file_hash
```
- **Lines 163–167:** Stricter than `store_original`: unknown/missing audio extensions immediately raise `ValueError` instead of silently defaulting.
- **Lines 168–171:** Optional `step_label` (e.g., `"name"`, `"pricing"`) is sanitized through `safe_path_segment` before joining as `_{safe_step}`—blocking traversal via form field `step_labels`!
- **Lines 173–190:** Identical containment check, `shutil.copy2`, `0o444` lock, and post-copy SHA-256 hash.

#### Metadata JSON Persistence
```python
# Lines 192–202
    def save_metadata(self, record: ProcessingAssetRecord) -> Path:
        dirs = self.init_bundle(record.product_id)
        safe_asset_id = safe_path_segment(record.asset_id, "asset_id")
        meta_file = resolve_within_base(dirs["metadata"], f"{safe_asset_id}_metadata.json")
        
        # Write to JSON
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(asdict(record), f, indent=2)
            
        logger.info(f"Persisted Product Master metadata: {meta_file}")
        return meta_file
```
- **Lines 193–195:** Initializes bundle and validates metadata filename inside `metadata/`.
- **Lines 198–199:** Converts nested dataclass tree via `asdict(record)` and writes UTF-8 indented JSON.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Archiving an Artisan's Marathi Pricing Voice Clip
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `161` | `self.init_bundle("diya_01")` | Creates `products/diya_01/{original,masks,cutouts,marketplace,thumbnails,audio,metadata}` | Guarantees bundle layout exists |
| 2 | `162–164` | `safe_clip_id`, `raw_ext` | `"clip_0_ab12cd34"`, `".m4a"` | Valid segment & in `_ALLOWED_AUDIO_EXTS` |
| 3 | `168–171` | `step_label="pricing"` | `suffix_part = "_pricing"` | Safe label appended |
| 4 | `182–184` | `copy2` + `chmod 0o444` | `.../audio/clip_0_ab12cd34_pricing.m4a` (`r--r--r--`) | Raw upload protected from accidental overwrite |
| 5 | `188–190` | `compute_sha256` | Returns `(dest_path, "9f86d08...")` | Audit fingerprint recorded |

#### Failure / Edge Path — Re-uploading Same `asset_id` or Bad Audio Extension
| Step | Line(s) | Function / Expression | Value / State After Step | Why This Happened |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `163–167` | `store_audio("p1", Path("bad.exe"), "c1")` | Raises `ValueError: Unsupported audio extension '.exe'` | Strict allowlist rejects executables |
| 2 | `140` | `store_original` called twice with identical `asset_id` on existing `0o444` file | Raises `PermissionError` on `shutil.copy2` | Previously locked read-only destination cannot be overwritten by `copy2` (and `init_bundle` didn't check existence) |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.4` (`safe_path_segment`, `resolve_within_base`, `ProcessingAssetRecord`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L2.1` (`stage_a_ingestion.py`), `L2.8` (`orchestrator.py`), `L4.8` (`system3/engine.py`), `L6.2`–`L6.4` (`api/server.py`), `L6.12` (`test_product_master_security.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Local structured directory + `chmod 444` vs S3/MinIO object storage:* For Kaggle single-node execution, local folders avoid running MinIO or paying S3 egress fees, while the `init_bundle()` abstraction keeps future migration to S3 bucket prefixes (`s3://bucket/products/{id}/original/...`) straightforward.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Non-atomic `save_metadata()` (lines 198–199):** Directly opens `meta_file` with `"w"`. If the process crashes mid-write (or two threads write simultaneously), the JSON file is left truncated/corrupt. Compare this to `system2/visual_search.py` (which *does* use `.tmp` + `Path.replace()`!).
  2. **`chmod 0o444` is advisory, not true immutability:** On Linux, `root` (the default user inside Kaggle Docker containers!) ignores `0o444` write restrictions entirely. Real immutability requires object-storage versioning / WORM policies (e.g., S3 Object Lock).
  3. **Inconsistent extension validation:** `store_audio` rejects invalid extensions with `ValueError`, whereas `store_original` silently rewrites `.exe` or `.bin` to `.jpg` (line 132).
  4. **Docstring drift:** `ProductMasterManager` docstring omits `audio/`, which `init_bundle` creates at line 111.
  5. **Minor duplication:** Lines 133–149 and 173–190 duplicate the exact copy/chmod/hash logic instead of sharing a private `_copy_immutable()` helper.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"How do you make `save_metadata()` crash-safe against partial JSON writes on Linux?"*
     **A:** Write to a unique temporary file in the *same directory* (same filesystem), flush and `os.fsync()` it, then call `os.replace(tmp_path, meta_file)`. POSIX `rename()` on the same filesystem is atomic—readers see either the complete old file or the complete new file, never half-written JSON.
  2. **Q:** *"Why hash the destination file after `shutil.copy2` rather than hashing `source_path` before copying?"*
     **A:** Hashing `dest_path` catches silent copy truncation, disk errors, or TOCTOU (time-of-check-to-time-of-use) swaps where `source_path` changes between hash and copy.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** In Python, call `ProductMasterManager(tmp).store_audio("p1", fake_wav, "c1", step_label="../evil")` and verify `safe_path_segment` blocks it. Then call `store_original` with a `.png` file, check `stat` shows `0444`, and see what happens if you run as non-root and call `store_original` a second time with the same `asset_id`.
- **Rebuild-From-Scratch Target:** Extract a shared `_copy_immutable(src, dest_dir, filename) -> tuple[Path, str]` helper and upgrade `save_metadata` to atomic `.tmp` + `os.fsync` + `os.replace`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `compute_sha256` use `while chunk := f.read(65536)` instead of `h.update(file_path.read_bytes())`?
   <details><summary>Reveal Answer</summary>Streaming in 64 KB chunks keeps memory usage constant ($O(1)$) regardless of whether the upload is 100 KB or 35 MB, preventing memory spikes when handling concurrent uploads.</details>
2. **Code-Trace:** What filename is written if you call `store_original("prod1", Path("/tmp/photo.weirdext!"), "a1")`?
   <details><summary>Reveal Answer</summary>`a1_original.jpg`. `.weirdext!` fails `_SAFE_EXT_RE` (`^\.[a-z0-9]{1,8}$`), so line 132 silently falls back to `".jpg"`.</details>
3. **Production Failure:** Inside a Kaggle Docker container running as `root`, does `os.chmod(dest_str, 0o444)` stop another Python bug from overwriting `original/`?
   <details><summary>Reveal Answer</summary>No. In Linux, the `root` user bypasses standard POSIX read-only permission bits (`0o444`). Real immutability requires S3 Object Lock / append-only storage or non-root service separation.</details>

---
### v3.1 Surgical Code Sync (`core/product_master.py`, Lines 197–208)

```python
# Lines 197-208
    def save_metadata(self, record: ProcessingAssetRecord) -> Path:
        dirs = self.init_bundle(record.product_id)
        safe_asset_id = safe_path_segment(record.asset_id, "asset_id")
        meta_file = resolve_within_base(dirs["metadata"], f"{safe_asset_id}_metadata.json")
        tmp_file = meta_file.with_name(f".{safe_asset_id}_{os.getpid()}.tmp")
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(asdict(record), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, meta_file)
        logger.info(f"Persisted Product Master metadata: {meta_file}")
        return meta_file
```

#### Updated Branch & Exception Matrix (Patched Lines)
| Line(s) | Condition / Exception | Trigger Input | Exact Action / Fallback |
|---|---|---|---|
| 201–206 | Process crash mid-write | Power loss during `json.dump` | Partial data stays in `.tmp`; live `*_metadata.json` remains intact until atomic `os.replace` |

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Non-atomic metadata writes replaced by write + `flush()` + `os.fsync()` + `os.replace()`.
- **NEW NOTE:** `.tmp` filename uses `os.getpid()` — concurrent threads writing the **same** `asset_id` simultaneously could collide on the temp filename (mitigate with `threading.get_ident()` or `uuid`).

