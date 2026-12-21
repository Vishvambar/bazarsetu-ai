# Level 5.4 — System 4 Multimodal Fuser (`system4/fuser.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 5.4 — System 4 Multimodal Fuser (system4/fuser.py)`
- **Strict Prerequisites:** `L1.2` (`CONFIG`), `L1.4` (`resolve_within_base`), `L3.1`, `L4.1`, `L5.1`–`L5.3`
- **Exact Source Scope:** `system4/fuser.py` (`Lines 1–267` — `fuse_product_modalities`)
- **What You Will Own After This Level:**
  1. Trace **all 3 fusion modes** (`full_multimodal`, `vision_only`, `voice_only`) and the fail-loud `FileNotFoundError` when neither modality exists.
  2. Understand the **precedence matrix** (which modality wins `product_name`, `primary_color`, `materials`, `dimensions`, `weight`, `price`, `seals`).
  3. Trace **idempotent re-fusion**: how calling `/fuse` again after Voice arrives preserves previously `human_confirmed` fields and `resolution_audit_log`!

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
An artisan's photo analysis (System 2) and voice note (System 3) don't always finish at the same second! Maybe the photo finishes first (`vision_only`), the seller confirms the material (`human_confirmed`), and 30 seconds later their voice note arrives!

`fuser.py` is the **master editor** who reads whatever files exist (`system2_intelligence.json` and/or `system3_voice.json`), stitches them together with clear source tags, runs the contradiction referee (`L5.2`) if both exist, and—crucially—**never wipes out a human-confirmed answer** when re-running later!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Idempotency + Monotonic Human Authority:** Re-running `fuse_product_modalities(pid)` after new input arrives must upgrade `vision_only → full_multimodal` *without* overwriting any field already tagged `provenance == HUMAN_CONFIRMED`—only refreshing its raw `vision_value` / `voice_value` side references!
- **Rejecting Non-Completed Voice Records (`_load_system3`):** If `system3_voice.json` somehow had `status != "completed"`, `_load_system3` returns `None` so junk rejected audio never poisons fusion.
- **Unwrapping Envelope JSON (`_load_system2`):** `system2_intelligence.json` wraps `result` alongside `export_domain_code` / `duplicate_matches`, so `raw.get("result") if "result" in raw else raw` handles both wrapped API files and bare `ProductIntelligenceOutput` test fixtures!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- Reads from `<storage_root>/products/{product_id}/metadata/`:
  - Optional `system2_intelligence.json`
  - Optional `system3_voice.json` (only if `status == "completed"`)
  - Optional existing `system4_multimodal.json` (for preserving `human_confirmed` + audit log)
- Writes: `metadata/system4_multimodal.json`.
- Returns: `MultimodalProductRecord`. Raises `FileNotFoundError` if *both* S2 and S3 are missing.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Loaders (`_load_system2`, `_load_system3`, `_load_existing_system4`)
```python
# Lines 33–62
def _load_system2(meta_dir: Path) -> Optional[ProductIntelligenceOutput]:
    p = resolve_within_base(meta_dir, "system2_intelligence.json")
    if not p.exists(): return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    payload = raw.get("result") if isinstance(raw, dict) and "result" in raw else raw
    if payload is None: return None
    return ProductIntelligenceOutput.model_validate(payload)

def _load_system3(meta_dir: Path) -> Optional[VoiceIntelligenceOutput]:
    p = resolve_within_base(meta_dir, "system3_voice.json")
    if not p.exists(): return None
    out = VoiceIntelligenceOutput.model_validate(json.loads(p.read_text(encoding="utf-8")))
    return out if out.status == "completed" else None

def _load_existing_system4(meta_dir: Path) -> Optional[MultimodalProductRecord]:
    p = resolve_within_base(meta_dir, "system4_multimodal.json")
    if not p.exists(): return None
    try:
        return MultimodalProductRecord.model_validate_json(p.read_text(encoding="utf-8"))
    except Exception:
        return None
```

#### Field Precedence & Idempotent Merge (`fuse_product_modalities`)
```python
# Lines 65–260 (core flow)
    # 1. Validate path safely via resolve_within_base
    # 2. Load s2, s3; raise FileNotFoundError if both None; load existing s4
    # 3. Determine fusion_mode & contradiction_check_status:
    #      both -> FULL_MULTIMODAL + EXECUTED
    #      s2   -> VISION_ONLY     + SKIPPED_PARTIAL_INPUT
    #      s3   -> VOICE_ONLY      + SKIPPED_PARTIAL_INPUT
    # 4. Populate fields from s2 (all VISUAL_OBSERVATION, certification_seals = IMAGE_OCR):
    #      product_name, category, domain_code, primary_color, materials, description_en, [certification_seals]
    # 5. Merge s3:
    #      product_name         -> OVERRIDES s2 value (SELLER_VOICE, conf=0.85), keeps vision_value!
    #      primary_color        -> keeps s2 value if present, ONLY attaches voice_value!
    #      materials            -> keeps s2 value if present, ONLY attaches voice_value!
    #      dimensions           -> DETERMINISTIC_NORMALIZED (0.90)
    #      weight_or_quantity   -> DETERMINISTIC_NORMALIZED (0.92, dict value + raw_text voice_value)
    #      production_time_days -> DETERMINISTIC_NORMALIZED (0.90)
    #      seller_cost_inr      -> DETERMINISTIC_NORMALIZED (0.95)
    # 6. Preserve human_confirmed fields & resolution_audit_log from existing s4!
    # 7. If both s2 and s3 exist: detect_contradictions(s2, s3); mark c.resolved=True if field in confirmed_field_names!
    # 8. Generate clarification_questions & needs_seller_review (unresolved conflicts UNION required MCQs)
    # 9. Persist metadata/system4_multimodal.json (ensure_ascii=False)
```

**Precedence Summary Table:**
| Field | Vision Only | Voice Only | Both Present (Unresolved) | Provenance When Both Present |
| :--- | :---: | :---: | :---: | :--- |
| `product_name` | S2 title | S3 name | **S3 wins** (`vision_value` kept) | `seller_voice` |
| `primary_color` | S2 family | S3 color[0] | **S2 wins** (`voice_value` kept) | `visual_observation` |
| `materials` | S2 list | S3 list | **S2 wins** (`voice_value` kept) | `visual_observation` |
| `certification_seals` | S2 seals | — | S2 seals | `image_ocr` |
| `dimensions / weight / days / cost` | — | S3 | S3 normalized | `deterministic_normalized` |
| Any seller-resolved field | — | — | **`human_confirmed` ALWAYS wins** | `human_confirmed` (`1.0`) |

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Upgrade From `vision_only` (With Confirmed Material) → `full_multimodal`
| Step | Line(s) | Action | State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `79–88` | Load `s2`, `s3`, `existing` | All 3 loaded | Voice arrived after initial confirmation |
| 2 | `89–92` | Mode check | `FULL_MULTIMODAL`, `EXECUTED` | Both modalities present |
| 3 | `149–177` | Apply `s3` | `product_name` uses S3; `materials` gets `voice_value` | Precedence rules |
| 4 | `208–221` | Re-apply `human_confirmed` | `materials` restored to seller's confirmed value (`conf=1.0`), audit log preserved | Idempotent human authority |
| 5 | `223–229` | `detect_contradictions` | `conflict_material_family.resolved = True` | Already confirmed by seller! |

#### Failure Path — Neither S2 Nor S3 Exists
| Step | Line(s) | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `82–85` | `s2 is None and s3 is None` | Raises `FileNotFoundError` | Maps to HTTP `404` in `api/server.py` |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`CONFIG`), `L1.4` (`resolve_within_base`), `L3.1`, `L4.1`, `L5.1`, `L5.2`, `L5.3`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.6` (`api/server.py` `/api/v1/system4/fuse/{product_id}`), `L6.14` (`test_system4_fusion.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Read-only S2/S3 files → materialized `system4_multimodal.json` vs overwriting S2/S3 in place:* Keeping S2 and S3 immutable lets you re-run fusion anytime rules improve (event-sourcing style!) with zero data loss.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Non-atomic write (line 248):** `out_path.write_text(...)` directly instead of `.tmp` + `replace()`.
  2. **Re-opening `resolve` bug when new conflict emerges:** If a seller confirmed `materials="Brass"` during `vision_only` (no voice yet), and LATER voice says `"Copper"`, line 227 **marks the brand-new voice conflict `c.resolved = True` automatically** without alerting the seller!
  3. **Corrupt `system2_intelligence.json` or `system3_voice.json` crashes** (`_load_existing_system4` wraps parse errors in `try/except`, whereas `_load_system2` and `_load_system3` don't!).
  4. **In-place mutation of `fields["primary_color"].voice_value` (line 162):** Works here since `FusedField` is fresh, and note `materials.confidence = min(m.confidence for m in s2.materials)` (line 131) is smartly pessimistic!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is keeping `system2_intelligence.json` and `system3_voice.json` untouched while writing `system4_multimodal.json` such a strong architectural pattern?"*
     **A:** It mirrors the **raw → derived materialized view** pattern (CQRS/event sourcing): you can fix a contradiction rule or upgrade precedence logic and deterministically recompute `system4_multimodal.json` across historical products without re-running expensive GPU VLM or paid ASR calls.
  2. **Q:** *"Explain the subtle edge case on line 227 when `vision_only` is confirmed before Voice arrives."*
     **A:** Because `confirmed_field_names` tracks only the *field name* (`"materials"`), not *which raw values* were compared during confirmation, a later contradictory voice claim (`"Copper"`) silently inherits `resolved=True`. Fix: store the confirmed snapshot's `(vision_value, voice_value)` and only auto-resolve if the new values still match!

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Write `system2_intelligence.json` (`materials=["Brass"]`), run `fuse_product_modalities`, resolve `"materials"` → `"Brass"`, then add `system3_voice.json` (`materials=["Wood"]`) and re-run `fuse_product_modalities`. Verify `conflict_material_family` is marked **`resolved=True`** even though the seller never heard the voice conflict!
- **Rebuild-From-Scratch Target:** Upgrade line 227 to compare `(vision_value, voice_value)` against `resolution_audit_log[-1]` before auto-marking a conflict resolved, and switch line 248 to atomic `.tmp` + `replace()`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `fuser.py` use `min(m.confidence for m in s2.materials)` for the fused `materials` confidence?
   <details><summary>Reveal Answer</summary>Conservative/pessimistic aggregation: if a composite product has one confident material (`0.95`) and one uncertain material (`0.55`), the fused material list should reflect the weakest link (`0.55`).</details>
2. **Code-Trace:** When both Vision (`"Copper Kalash"`) and Voice (`"Tambat Kalash"`) exist with no prior `human_confirmed` field, which value becomes `fields["product_name"].value`?
   <details><summary>Reveal Answer</summary>`"Tambat Kalash"` (`SELLER_VOICE`, confidence `0.85`), while `"Copper Kalash"` is preserved in `vision_value` (lines 149–159).</details>
3. **Production Failure:** Both `system2_intelligence.json` and `system3_voice.json` exist, but `system3_voice.json` has `status="quality_rejected"`. What `fusion_mode` does `fuse_product_modalities` emit?
   <details><summary>Reveal Answer</summary>`FusionMode.VISION_ONLY` with `ContradictionCheckStatus.SKIPPED_PARTIAL_INPUT`—`_load_system3` ignores any voice file where `status != "completed"` (lines 50–51).</details>

---
### v3.1 Surgical Code Sync (`system4/fuser.py`, Lines 209–232 & 253–259)

```python
# Lines 209-232 (only auto-resolve if conflict snapshot matches previous confirmed pair!)
    latest_confirmed_pair: Dict[str, tuple] = {}
    if existing:
        for entry in existing.resolution_audit_log:
            latest_confirmed_pair[entry.field] = (entry.previous_vision_value, entry.previous_voice_value)
    ...
        for c in raw_conflicts:
            if c.field_name in confirmed_field_names:
                prev_pair = latest_confirmed_pair.get(c.field_name)
                if prev_pair is not None and prev_pair == (c.vision_value, c.voice_value):
                    c.resolved = True
            contradictions.append(c)

# Lines 253-259 (atomic write)
    out_path = resolve_within_base(meta_dir, "system4_multimodal.json")
    tmp_path = out_path.with_name(f".system4_{product_id}.tmp")
    tmp_path.write_text(json.dumps(record.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** A prior `human_confirmed` resolution can no longer silently auto-resolve a **brand new** contradicting voice/vision pair on re-fusion.
- **FIXED:** Writes atomically via temp file + `replace()`.

