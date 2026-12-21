# Level 6.9 — System 2 Golden Cutout Generator & Archive Manager (`eval/prepare_system2_golden.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.9 — System 2 Golden Cutout Generator (eval/prepare_system2_golden.py)`
- **Strict Prerequisites:** `L2.8` (`System1Pipeline`)
- **Exact Source Scope:** `eval/prepare_system2_golden.py` (**Lines 1–188**) — `MIN_STAGE_A_DIM`, `UPSCALE_MIN_SIDE`, `DEFAULT_RESTORE_CANDIDATES`, `ensure_min_stage_a_resolution`, `export_golden_zip`, `restore_golden_zip`, `find_restore_archive`, `main`.
- **What You Will Own After This Level:**
  1. Explain why System 2 evaluation **caches Stage G white-background cutouts in a portable zip** across ephemeral Kaggle session restarts.
  2. Trace **Zip-Slip path-traversal defense** inside `restore_golden_zip()` (`Path(member.filename).name` + `resolve()` containment check!).
  3. Understand how legacy low-res benchmark thumbnails (`< 256 px`) are upscaled via Lanczos in a temp folder *without* loosening Stage A's production gate.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Kaggle deletes `/kaggle/working/` every time a session times out. Re-running BiRefNet on all 52 dataset images every single time you tweak a System 2 prompt wastes minutes!

`prepare_system2_golden.py` acts like a **batch freezer**: run System 1 once on `cuda:0`, save all 52 clean studio PNGs into `storage/golden/`, zip them up (`golden_cutouts.zip`), and on future sessions instantly unzip them (`--auto-restore --missing-only`) without even loading BiRefNet!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Zip-Slip Vulnerability:** Malicious zip entries named `"../../.bashrc"` can overwrite arbitrary files when extracted with `zf.extractall()`. Taking only `Path(member.filename).name` + checking `str(dest).startswith(str(golden_root))` stops Zip-Slip cold! *(Minor note: missing `+ os.sep` sibling-prefix check—same lesson as `L1.4`!)*
- **Short-Circuit Avoiding Heavy Model Init:** Checking `if not pending: return` *before* constructing `System1Pipeline(gpu_ids=[0])` saves loading BiRefNet entirely when the zip restore filled all 52 PNGs!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- Reads: `dataset/dataset_manifest.json` (`43` products, `52` view images).
- Flags: `--missing-only`, `--export-zip PATH`, `--restore-zip PATH`, `--auto-restore`.
- Outputs: `storage/golden/*.png` + optional portable `.zip`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

- **Lines 41–58 (`ensure_min_stage_a_resolution`):** If `min(w, h) < 256`, scales up proportionally with `Image.Resampling.LANCZOS` so shortest side equals `384 px`, writing into a `tempfile.TemporaryDirectory()` so `dataset/raw/` stays untouched!
- **Lines 61–70 (`export_golden_zip`):** Archives `sorted(golden_dir.glob("*.png"))` flat (`arcname=f.name`) with `ZIP_DEFLATED`.
- **Lines 73–91 (`restore_golden_zip`):** Skips dirs and non-`.png` entries, strips directory prefixes via `Path(member.filename).name`, enforces `str(dest).startswith(str(golden_root))`, and streams bytes via `shutil.copyfileobj`.
- **Lines 94–101 (`find_restore_archive`):** Checks explicit path, else `/kaggle/input/bazarsetu-golden-cutouts/golden_cutouts.zip`, `/kaggle/working/golden_cutouts.zip`, and `dataset/golden_cutouts.zip`.
- **Lines 104–188 (`main`):** Restores zip if requested → computes `pending` list → early-returns before initializing `System1Pipeline(gpu_ids=[0])` if all images present → runs `process_single(..., force=True)` and copies `marketplace_image_path` → `storage/golden/<target>` → optionally exports zip.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Warm Restore on Kaggle Restart
| Step | Line(s) | Action | State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `135–138` | `--auto-restore` finds zip | Extracts 52 PNGs to `storage/golden/` | Skips GPU recompute |
| 2 | `146–159` | `--missing-only` builds `pending` | `pending == []` | Early return; BiRefNet never loaded! |

#### Edge Case — Legacy `153×306` Image & Malicious Zip Member
| Step | Line(s) | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `49–56` | `ensure_min_stage_a_resolution` | Upscales to `384×768` in temp dir | Passes Stage A `>= 256 px` without relaxing prod gate |
| 2 | `81–84` | Zip entry `"../../evil.png"` | `safe_name = "evil.png"` extracted inside `golden/` | Stripped directory traversal |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L2.8` (`System1Pipeline`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.11` (all 3 Kaggle System 2 runner/profiler/verifier scripts import `find_restore_archive` & `restore_golden_zip`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Missing `+ os.sep` in line 84:** `str(dest).startswith(str(golden_root))` is vulnerable to sibling-prefix mismatch (though `Path(member.filename).name` already strips separators, making actual escape impossible here—still sloppy compared to `L1.4`'s `resolve_within_base`!).
  2. **Copy format extension mismatch (line 173):** `res.marketplace_image_path` is a **WebP** file (`*_marketplace.webp`), yet `shutil.copy2(src_out, target_path)` copies those raw WebP bytes directly into a filename ending in **`.png`**! (PIL sniffs magic bytes so it still loads, though strict PNG tools break!)
  3. **No zip bomb decompression size cap** inside `restore_golden_zip`.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why upscale `< 256 px` legacy eval images in a temp folder instead of lowering Stage A's `MIN_DIMENSION` constant?"*
     **A:** Never weaken production validation gates to accommodate old test fixtures! Upscaling only in the offline eval prep script keeps production guardrails intact.
  2. **Q:** *"What subtle format bug hides in line 173 (`shutil.copy2(src_out, target_path)`)?"*
     **A:** System 1 saves `marketplace_image_path` encoded as **WebP** (`IMWRITE_WEBP_QUALITY=92`), while `manifest["golden_views"]` names files `*.png`. `copy2` renames WebP bytes as `.png` without transcoding!

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Check a golden image's true magic header (`file storage/golden/*.png` once generated)—or trace line 173 to verify why `src_out.suffix == ".webp"` while `target_path.suffix == ".png"`.
- **Rebuild-From-Scratch Target:** Replace `shutil.copy2(src_out, target_path)` with `Image.open(src_out).save(target_path, format="PNG")` and reuse `core.product_master.resolve_within_base` inside `restore_golden_zip`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `main()` compute `pending` *before* instantiating `System1Pipeline(gpu_ids=[0])`?
   <details><summary>Reveal Answer</summary>When `--restore-zip` / `--auto-restore` already populated all 52 images, skipping `System1Pipeline` avoids wasting time and VRAM loading BiRefNet.</details>
2. **Code-Trace:** If `restore_golden_zip` encounters a member named `"subdir/hack.py"`, what happens?
   <details><summary>Reveal Answer</summary>`safe_name = "hack.py"` fails `if not safe_name.endswith(".png"): continue` (line 82) and is skipped.</details>
3. **Production Failure:** A strict PNG parser tries to read a golden cutout generated by line 173. Why does it fail?
   <details><summary>Reveal Answer</summary>The file actually contains WebP-encoded bytes (copied from `*_marketplace.webp`), merely renamed `.png`.</details>

