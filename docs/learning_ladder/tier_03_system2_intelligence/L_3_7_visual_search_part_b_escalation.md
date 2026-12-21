# Level 3.7 — Visual Search Part B: Gemma-Native High-Res Label Escalation (`system2/visual_search.py`, Lines 180–321)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.7 — Visual Search Part B: High-Res Label Escalation`
- **Strict Prerequisites:** `L3.5` (`System2Engine.predict`), `L3.6` (`should_escalate_label`, `resolve_within_base`)
- **Exact Source Scope:** `system2/visual_search.py` (**Lines 180–321**) — `resolve_original_image_path`, `prepare_highres_label_crop`, and `escalate_label_inspection`.
- **What You Will Own After This Level:**
  1. Explain why BazarSetu performs **Gemma-native high-res re-inspection** from `original/` instead of deploying a separate PaddleOCR engine!
  2. Trace the exact **merge logic** (deduplicated union of seals/snippets, max legibility confidence, clearing `needs_highres_label_crop`, appending `"escalation_crop_view"`).
  3. Catch real edge-case risks (center 85% crop slicing off corner hangtags, temp-file collision on concurrent calls for the same `product_id`, trusting `esc_out.certification_seals` blindly).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
When an artisan photographs a silk saree with a tiny `Silk Mark` hangtag or a mango pickle jar with small `FSSAI` print, Gemma 4's first quick look (`768 px`) notices *"I see a logo/tag, but it's too tiny to read confidently."*

Instead of booting up a totally separate OCR tool (which eats extra VRAM and breaks on stylized craft seals), Part B walks back to the **vault drawer (`products/{id}/original/`)**, grabs the crisp untouched full-resolution phone photo, gently zooms in (central 85% at `960 px` patch-aligned), and asks **Gemma 4 itself** to take a second close-up look—then folds the newly discovered seals and text snippets back into the original result.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Cascaded / Two-Pass Visual Routing:** Cheap first pass handles 80–90% of products fast; only flagged uncertain cases pay for the high-res second pass. Classic latency/accuracy trade-off!
- **Monotonic Merge (Idempotent Union):** Merging `initial_output` + `esc_out` uses order-preserving deduplicated union (`if s not in existing_seals: append`) and `max()` on confidence—guaranteeing escalation never *erases* seals already spotted in Pass 1.
- **`try ... finally` Cleanup:** Guarantees the temporary `_escalation.jpg` file is deleted even if Gemma 4 raises an exception mid-inference.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `resolve_original_image_path(product_id, storage_root=None, explicit_path=None) -> Optional[Path]`
- `prepare_highres_label_crop(source_image_path, output_path=None, max_dim=960, center_focus_ratio=0.85) -> Path`
- `escalate_label_inspection(product_id, initial_output, engine, storage_root=None, explicit_original_path=None, fallback_view_path=None, force=False) -> Tuple[ProductIntelligenceOutput, bool]`

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Locating the Vault Original & Preparing the 960px Crop
```python
# Lines 182–238
def resolve_original_image_path(product_id, storage_root=None, explicit_path=None) -> Optional[Path]:
    if explicit_path:
        cand = Path(explicit_path)
        if cand.exists():
            return cand
    root = Path(storage_root) if storage_root else CONFIG.storage_root
    orig_dir = resolve_within_base(root / "products", product_id, "original")
    if orig_dir.exists():
        files = sorted([p for p in orig_dir.iterdir() if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
        if files:
            return files[0]
    return None

def prepare_highres_label_crop(source_image_path, output_path=None, max_dim=960, center_focus_ratio=0.85) -> Path:
    src = Path(source_image_path)
    if not src.exists():
        raise FileNotFoundError(f"Original image for label escalation not found: {src}")
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if 0.5 <= center_focus_ratio < 0.99 and min(w, h) >= 320:
            crop_w = int(round(w * center_focus_ratio))
            crop_h = int(round(h * center_focus_ratio))
            left = max(0, (w - crop_w) // 2)
            top = max(0, (h - crop_h) // 2)
            rgb = rgb.crop((left, top, left + crop_w, top + crop_h))
        aligned = compute_patch_aligned_size(rgb.width, rgb.height, max_dim=max_dim)
        if rgb.size != aligned:
            rgb = rgb.resize(aligned, Image.Resampling.LANCZOS)
        dest = Path(output_path) if output_path else src.with_name(f"{src.stem}_esc960.jpg")
        dest.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dest, format="JPEG", quality=94)
        return dest
```
- **Lines 191–197:** Uses `resolve_within_base` (path-traversal safe!) and picks the **newest** file in `original/` (`st_mtime` descending).
- **Lines 218–226:** Trims `7.5%` from each edge (`center_focus_ratio=0.85`) when `min(w, h) >= 320`, then snaps to `48 px` patch multiples capped at `960 px` and saves at JPEG `quality=94`. *(Subtle mismatch: `engine.build_messages` then re-encodes it down to `escalation_max_dim=864` at `quality=92`!)*

#### `escalate_label_inspection()` — Second Pass & Merge
```python
# Lines 241–321
def escalate_label_inspection(product_id, initial_output, engine, storage_root=None, explicit_original_path=None, fallback_view_path=None, force=False):
    if not force and not should_escalate_label(initial_output):
        return initial_output, False

    source_path = resolve_original_image_path(product_id, storage_root, explicit_original_path)
    if source_path is None and fallback_view_path:
        cand = Path(fallback_view_path)
        if cand.exists():
            source_path = cand
    if source_path is None:
        return initial_output, False

    root = Path(storage_root) if storage_root else CONFIG.storage_root
    crop_dest = root / "temp_uploads" / f"{product_id}_escalation.jpg"
    crop_path = prepare_highres_label_crop(source_path, output_path=crop_dest)
    try:
        esc_dict = engine.predict(product_id=product_id, views={"escalation_crop_view": str(crop_path)}, escalation_mode=True)
        esc_out = ProductIntelligenceOutput.model_validate(esc_dict)
    finally:
        if crop_path.exists():
            try: crop_path.unlink()
            except OSError: pass

    merged = initial_output.model_dump()
    # Union seals (order-preserving)
    existing_seals = list(merged["text_and_seals"].get("certification_seals") or [])
    for s in esc_out.text_and_seals.certification_seals:
        if s and s not in existing_seals:
            existing_seals.append(s)
    merged["text_and_seals"]["certification_seals"] = existing_seals

    # Union snippets (capped at 3)
    existing_snippets = list(merged["text_and_seals"].get("visible_text_snippets") or [])
    for snip in esc_out.text_and_seals.visible_text_snippets:
        if snip and snip not in existing_snippets and len(existing_snippets) < 3:
            existing_snippets.append(snip)
    merged["text_and_seals"]["visible_text_snippets"] = existing_snippets

    # Fill missing brand mark, take max legibility, clear crop flag, record view
    if esc_out.text_and_seals.brand_or_artisan_mark and not merged["text_and_seals"].get("brand_or_artisan_mark"):
        merged["text_and_seals"]["brand_or_artisan_mark"] = esc_out.text_and_seals.brand_or_artisan_mark
    merged["text_and_seals"]["text_legibility_confidence"] = max(
        float(merged["text_and_seals"].get("text_legibility_confidence", 0.0)),
        float(esc_out.text_and_seals.text_legibility_confidence),
    )
    merged["text_and_seals"]["needs_highres_label_crop"] = False
    merged["text_and_seals"]["has_visible_text"] = bool(merged["text_and_seals"]["has_visible_text"] or existing_seals or existing_snippets)
    views_proc = list(merged["audit_telemetry"].get("views_processed") or [])
    if "escalation_crop_view" not in views_proc:
        views_proc.append("escalation_crop_view")
    merged["audit_telemetry"]["views_processed"] = views_proc
    return ProductIntelligenceOutput.model_validate(merged), True
```
- **Line 258:** Note `fallback_view_path` covers System 2 direct API calls where no System 1 `original/` folder exists.
- **Line 266:** `finally` cleans up temp JPEG cleanly.
- **Lines 274–321:** Only updates `text_and_seals` and `audit_telemetry.views_processed`—preserves Pass 1's taxonomy/colors/materials untouched!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Pickle Jar With Blurry `FSSAI` Label
| Step | Line(s) | Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `250` | `should_escalate_label(init)` | `True` (`has_visible_text=True, legib=0.55`) | Triggers second pass |
| 2 | `253–264` | `resolve_original_image_path` → `prepare_highres_label_crop` | Temp `960px` JPEG crop from `original/` | Better detail than Studio cutout |
| 3 | `267` | `engine.predict(..., escalation_mode=True)` | Finds `["FSSAI"]`, `legib=0.92` | Close-up makes text legible |
| 4 | `282–321` | Merge & cleanup | Temp file deleted; `seals=["FSSAI"]`, `legib=0.92`, `needs_highres_label_crop=False`, returns `(out, True)` | Audit trail updated |

#### Edge / Failure Path — Corner Hangtag Cropped Out
| Step | Line(s) | Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `222–226` | `center_focus_ratio=0.85` on `1000×1000` | Crops `[75:925, 75:925]` | If a `Silk Mark` tag sits in the outer `75px` margin, it gets sliced OFF! |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`CONFIG`), `L1.4` (`resolve_within_base`), `L3.1`, `L3.3` (`compute_patch_aligned_size`), `L3.5` (`System2Engine`), `L3.6` (`should_escalate_label`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.5` (`api/server.py` System 2 pipeline).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Gemma-native second pass vs PaddleOCR:* Eliminates an extra heavyweight OCR dependency, avoids VRAM fragmentation, and reads stylized graphical certification icons (`Silk Mark` butterfly, `GI Tag` pin) that text-only OCR completely misses.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Double lossy JPEG re-encoding:** `prepare_highres_label_crop` saves at `960 px` `quality=94` (line 237), then `engine.build_messages` shrinks it to `escalation_max_dim=864` and re-compresses at `quality=92`!
  2. **Deterministic temp filename (`f"{product_id}_escalation.jpg"`):** Doesn't use `safe_path_segment` (safe only if caller sanitized `product_id` first) and isn't UUID-unique under concurrent forced runs.
  3. **Blindly trusts `center_focus_ratio=0.85`:** Can cut off hangtags/logo cards positioned near left/right borders!
  4. **Case-sensitive seal deduplication (`s not in existing_seals`):** `"Silk Mark"` and `"silk mark"` both survive as separate entries.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why keep `original/` immutable in System 1 when System 2 primarily inspects Stage G white-background studio images?"*
     **A:** System 1 matting can occasionally clip a dangling hangtag or lose subtle edge text. Having `original/` lets System 2's escalation pass recover tags/labels directly from raw uncropped sensor pixels!
  2. **Q:** *"Why does `escalate_label_inspection` merge ONLY `text_and_seals` instead of replacing the entire `ProductIntelligenceOutput`?"*
     **A:** A tight center crop loses global framing cues (`physical_scale`, `composition_type`, full-product category). Keeping Pass 1 for holistic structure and Pass 2 solely for text/seals gets the best of both resolutions.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Create a `1000×1000` white image with a red square drawn at `(10, 10, 60, 60)` (top-left corner). Run `prepare_highres_label_crop()` and confirm the red square completely disappears from the saved crop!
- **Rebuild-From-Scratch Target:** Rewrite the merge block (Lines 280–321) using case-insensitive seal deduplication and passing `max_dim=engine.cfg.escalation_max_dim` to eliminate double resize.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `escalate_label_inspection` never trigger PaddleOCR even when `needs_highres_label_crop=True`?
   <details><summary>Reveal Answer</summary>BazarSetu deliberately uses a Gemma-native high-res crop pass so one model handles both text and graphical seals (like the Silk Mark butterfly) with zero extra OCR VRAM or dependencies.</details>
2. **Code-Trace:** If `initial_output` has `certification_seals=["Silk Mark"]` and `esc_out` returns `["silk mark", "GI Tag"]`, what list is stored after merging?
   <details><summary>Reveal Answer</summary>`["Silk Mark", "silk mark", "GI Tag"]` — line 284 performs case-sensitive membership checking (`s not in existing_seals`).</details>
3. **Production Failure:** A saree's `GI Tag` hangs right near the bottom-right corner (`x=960, y=950` on a `1000×1000` original). What does `prepare_highres_label_crop` do to it?
   <details><summary>Reveal Answer</summary>With `center_focus_ratio=0.85`, lines 222–226 crop to `[75:925, 75:925]`, completely slicing off the `GI Tag` before Gemma 4 sees the escalation image.</details>

