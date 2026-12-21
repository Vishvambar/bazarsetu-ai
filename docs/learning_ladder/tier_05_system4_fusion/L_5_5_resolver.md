# Level 5.5 — System 4 Conflict Resolver & Audit Logger (`system4/resolver.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 5.5 — System 4 Conflict Resolver & Audit Logger`
- **Strict Prerequisites:** `L1.2` (`CONFIG`), `L1.4` (`resolve_within_base`), `L5.1` (`MultimodalProductRecord`, `ResolutionAuditEntry`), `L5.3` (`generate_clarification_mcqs`)
- **Exact Source Scope:** `system4/resolver.py` (`Lines 1–128` — `_ALLOWED_TARGET_FIELDS`, `resolve_multimodal_record`)
- **What You Will Own After This Level:**
  1. Trace how seller answers (keyed by *either* `question_id` like `"resolve_conflict_material_family"` OR raw `target_field` like `"materials"`) update ONLY `system4_multimodal.json`.
  2. Understand why every resolved field gets `provenance=HUMAN_CONFIRMED`, `confidence=1.0`, and an immutable `ResolutionAuditEntry` snapshot.
  3. Catch real gaps (non-atomic write, accepting arbitrary keys without allowlist, no `resolved_by` actor, skipping empty answers silently).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
When the artisan taps their final answer on a conflict card (say picking `"Brass"` over `"Copper"` or typing `"₹450"`), `resolver.py` is the **court clerk stamping the final verdict** onto `system4_multimodal.json`:
- Marks the field as `HUMAN_CONFIRMED` with `100%` confidence (`1.0`).
- Checks off the contradiction as `resolved = True`.
- Writes a permanent audit line showing what Vision claimed, what Voice claimed, what the seller decided, and the exact UTC timestamp.
- Recomputes any remaining unanswered questions—and **never touches** `system2_intelligence.json` or `system3_voice.json`!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Dual Key Mapping (`qid_to_field.get(key, key)`):** Lets clients submit answers cleanly using the MCQ's `question_id` (`"resolve_conflict_color_family"`) OR directly by field name (`"primary_color"`).
- **Append-Only Audit Log:** `record.resolution_audit_log.append(...)` records every change sequentially—never overwriting previous audit entries even if the seller edits an answer twice!
- **Pydantic Round-Trip (`model_validate_json` → mutate → `model_dump_json`):** Clean single-step JSON deserialization and serialization in Pydantic v2.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `resolve_multimodal_record(product_id: str, answers: Dict[str, Any], storage_root: Optional[Path] = None) -> MultimodalProductRecord`.
- Raises `FileNotFoundError` if `system4_multimodal.json` doesn't exist yet (caller must run `/fuse` first!).
- Writes back ONLY `metadata/system4_multimodal.json`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

```python
# Lines 27–109
def resolve_multimodal_record(product_id, answers: Dict[str, Any], storage_root=None) -> MultimodalProductRecord:
    root = Path(storage_root) if storage_root else CONFIG.storage_root
    products_root = root.resolve() / "products"
    product_dir = resolve_within_base(products_root, product_id)
    meta_dir = product_dir / "metadata"
    s4_path = resolve_within_base(meta_dir, "system4_multimodal.json")

    if not s4_path.exists():
        raise FileNotFoundError(f"System 4 multimodal record not found for product_id='{product_id}'. Run /fuse first.")

    record = MultimodalProductRecord.model_validate_json(s4_path.read_text(encoding="utf-8"))
    now_iso = datetime.now(timezone.utc).isoformat()

    qid_to_field = {q.question_id: q.target_field for q in record.clarification_questions}
    conflict_by_field = {c.field_name: c for c in record.contradictions}

    for key, val in answers.items():
        if val is None or (isinstance(val, str) and not val.strip()):
            continue

        target_field = qid_to_field.get(key, key)
        existing_field = record.fields.get(target_field)
        conflict = conflict_by_field.get(target_field)

        prev_vis = conflict.vision_value if conflict is not None else (existing_field.vision_value if existing_field else None)
        prev_voice = conflict.voice_value if conflict is not None else (existing_field.voice_value if existing_field else None)

        record.fields[target_field] = FusedField(
            value=val, provenance=ProvenanceSource.HUMAN_CONFIRMED, confidence=1.0,
            vision_value=prev_vis, voice_value=prev_voice,
        )
        if conflict is not None:
            conflict.resolved = True

        record.resolution_audit_log.append(
            ResolutionAuditEntry(
                field=target_field, previous_vision_value=prev_vis,
                previous_voice_value=prev_voice, confirmed_value=val, resolved_at_iso=now_iso,
            )
        )

    record.clarification_questions = generate_clarification_mcqs(record.fusion_mode, record.fields, record.contradictions)
    record.needs_seller_review = sorted({c.field_name for c in record.contradictions if not c.resolved} | {q.target_field for q in record.clarification_questions if q.required})
    record.updated_at_iso = now_iso
    s4_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return record
```
- **Lines 54–55:** Builds fast O(1) lookup dicts before looping over `answers`.
- **Lines 61–62:** Preserves raw conflicting `vision_value` and `voice_value` even after resolution!
- **Lines 95–103:** Re-generates `clarification_questions` so resolved cards disappear immediately and recalculates `needs_seller_review` (becomes `[]` once all conflicts + required fields are answered!).

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Seller Resolves Material Conflict & Adds Selling Price
| Step | Line(s) | Action | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `54–60` | `answers = {"resolve_conflict_material_family": "Brass", "complete_seller_cost_inr": 450}` | `target_field` → `"materials"`, `"seller_cost_inr"` | Mapped via `qid_to_field` |
| 2 | `74–82` | Update `fields` & `conflict.resolved` | Both `provenance=HUMAN_CONFIRMED, conf=1.0`, conflict resolved | Seller verdict locked |
| 3 | `84–92` | Append audit log | 2 `ResolutionAuditEntry` items added | Permanent traceability |
| 4 | `95–104` | Recompute MCQs & save | `clarification_questions=[]`, `needs_seller_review=[]` | Ready to publish! |

#### Failure Path — Calling `/resolve` Before `/fuse`
| Step | Line(s) | Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `45–48` | `s4_path.exists() == False` | Raises `FileNotFoundError` | Maps to HTTP `404` |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2`, `L1.4`, `L5.1`, `L5.3`. *(Package re-export: `system4/__init__.py`.)*
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.6` (`api/server.py` `/api/v1/system4/resolve/{product_id}`), `L6.14` (`test_system4_fusion.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Mutating only `system4_multimodal.json` vs mutating S2/S3 files:* Keeps upstream AI predictions strictly immutable so offline model-vs-human accuracy metrics stay pure.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Arbitrary field injection via `qid_to_field.get(key, key)` (line 61):** Passing `{"hacked_field": "anything"}` blindly inserts it into `record.fields` and appends to `resolution_audit_log`! No allowlist of valid catalog fields.
  2. **Non-atomic write (line 105):** Direct `write_text` without `.tmp` + `replace()` and no file lock if two `/resolve` requests race for the same `product_id`.
  3. **Multiple conflicts on same `field_name`:** `conflict_by_field` (line 55) would overwrite earlier conflicts if two existed for one field.
  4. **Type coercion missing:** If a client sends `"450"` (string) for `seller_cost_inr`, it stores string `"450"` instead of `float(450)`.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why shouldn't `resolve_multimodal_record` also overwrite `system2_intelligence.json` with the seller's answer?"*
     **A:** Overwriting model outputs destroys ground-truth telemetry—you lose the ability to measure model error rates (`model_pred != human_confirmed`) for monitoring, calibration, and future fine-tuning datasets.
  2. **Q:** *"What race condition occurs if two tabs submit `/resolve` for the same `product_id` at the same millisecond?"*
     **A:** Classic **lost update**: both read the old `system4_multimodal.json`, apply only their own single answer, and the second write silently overwrites the first. Fix: per-product lock or optimistic concurrency (`version` / `ETag` check).

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Pass `{"totally_fake_field": 123}` to `resolve_multimodal_record()` and confirm it lands directly inside `record.fields` and `resolution_audit_log`!
- **Rebuild-From-Scratch Target:** Add a valid-field allowlist, atomic `.tmp` + `replace()` write, and optimistic `expected_updated_at` check rejecting stale concurrent edits.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `resolve_multimodal_record` recompute `clarification_questions` after applying `answers`?
   <details><summary>Reveal Answer</summary>So any resolved conflict or answered required field is cleanly removed from pending MCQs and `needs_seller_review` stays in sync with `record.fields`.</details>
2. **Code-Trace:** If `answers={"resolve_conflict_color_family": "   "}` (whitespace only), what happens?
   <details><summary>Reveal Answer</summary>Line 58–59 skips it (`isinstance(val, str) and not val.strip()`), leaving the conflict unresolved.</details>
3. **Production Failure:** A mobile client mistakenly sends `"price": 500` instead of `"complete_seller_cost_inr": 500`. What happens?
   <details><summary>Reveal Answer</summary>It stores an unexpected `"price": 500` key in `record.fields`, while `"seller_cost_inr"` stays missing and `complete_seller_cost_inr` remains in `needs_seller_review`!</details>

---
### v3.1 Surgical Code Sync (`system4/resolver.py`, Lines 27–39, 75–76 & 123–125)

```python
# Lines 27-39
_ALLOWED_TARGET_FIELDS = frozenset({
    "product_name", "category", "domain_code", "primary_color", "materials",
    "description_en", "certification_seals", "dimensions", "weight_or_quantity",
    "production_time_days", "seller_cost_inr",
})

# Lines 75-76
        if target_field not in _ALLOWED_TARGET_FIELDS:
            raise ValueError(f"Unsupported resolution field: {target_field!r}")

# Lines 123-125 (atomic write)
    tmp_path = s4_path.with_name(f".system4_resolve_{product_id}.tmp")
    tmp_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(s4_path)
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Arbitrary/typo keys (e.g., `"bogus_key"` or `"conflict_material_family"` instead of `"materials"`) now fail loudly with `ValueError`.
- **FIXED:** Writes atomically via temp file + `replace()`.

