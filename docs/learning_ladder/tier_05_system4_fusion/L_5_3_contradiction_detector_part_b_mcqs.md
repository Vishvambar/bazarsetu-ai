# Level 5.3 — Contradiction Detector Part B: Clarification MCQs (`system4/contradiction_detector.py`, Lines 206–303)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 5.3 — Contradiction Detector Part B: Clarification MCQs`
- **Strict Prerequisites:** `L5.2` (`detect_contradictions`, `ContradictionRecord`, `FusedField`, `FusionMode`, `ProductMCQ`)
- **Exact Source Scope:** `system4/contradiction_detector.py` Part B (`Lines 236–333` — `generate_clarification_mcqs`)
- **What You Will Own After This Level:**
  1. Trace how unresolved contradictions convert directly into 2-option **tie-breaker MCQs** (`use_voice` vs `use_vision`, with `allow_custom_input=True`).
  2. Understand the **missing-critical-field** triggers (`seller_cost_inr`, `weight_or_quantity`/`dimensions`, and `primary_color` only when `fusion_mode == VOICE_ONLY`).
  3. Catch subtle UX/precedence nuance (`default_option_id="use_voice"` vs `is_model_prediction=True` on `use_vision`).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Once the referee (`L5.2`) spots a clash—say the jar label reads `"500g"` while the seller said `"1 kg"`—Part B prints **one simple question card** for the artisan's phone:
- *"Label OCR shows '500 g' (500.0g), but seller voice stated '1 kg' (1000.0g). Which value is correct?"*
  - Button 1 (pre-selected): `Seller Voice: 1 kg`
  - Button 2: `Photo / Label: 500 g`
  - Or type a custom value!

If there are zero conflicts, it only asks for genuinely missing critical specs (like selling price if not spoken yet).

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Human-in-the-Loop Tie Breaking:** System 4 *never* silently overwrites a conflict! It surfaces both options side by side with `required=True` and lets the seller decide—respecting seller agency (`default_option_id="use_voice"`) while labeling the photo option (`is_model_prediction=True`).
- **`seen_targets` Guard:** Prevents asking *both* a conflict MCQ and a missing-field MCQ about the exact same `target_field`.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `generate_clarification_mcqs(fusion_mode: FusionMode, fields: Dict[str, FusedField], contradictions: List[ContradictionRecord]) -> List[ProductMCQ]`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

```python
# Lines 206–303
def generate_clarification_mcqs(fusion_mode, fields, contradictions) -> List[ProductMCQ]:
    mcqs = []
    seen_targets = set()

    # 1. Conflict-resolution MCQs (only for unresolved conflicts!)
    for c in contradictions:
        if c.resolved:
            continue
        seen_targets.add(c.field_name)
        mcqs.append(
            ProductMCQ(
                question_id=f"resolve_{c.conflict_id}",
                target_field=c.field_name,
                purpose="verify_prediction",
                question_text=f"{c.reason} Which value is correct?",
                options=[
                    QuestionOption(option_id="use_voice", label=f"Seller Voice: {c.voice_value}", value=c.voice_value, is_model_prediction=False),
                    QuestionOption(option_id="use_vision", label=f"Photo / Label: {c.vision_value}", value=c.vision_value, is_model_prediction=True),
                ],
                allow_multiple=False, allow_custom_input=True, default_option_id="use_voice", required=True,
            )
        )

    # 2. Missing critical fields
    if "seller_cost_inr" not in fields and "seller_cost_inr" not in seen_targets:
        mcqs.append(ProductMCQ(question_id="complete_seller_cost_inr", target_field="seller_cost_inr", purpose="complete_catalog", options=[250, 500, 1000], allow_custom_input=True, required=True))

    if "weight_or_quantity" not in fields and "dimensions" not in fields and "weight_or_quantity" not in seen_targets:
        mcqs.append(ProductMCQ(question_id="complete_weight_or_dimensions", target_field="weight_or_quantity", purpose="complete_catalog", options=["250 g", "500 g", "1 kg"], allow_custom_input=True, required=False))

    if fusion_mode == FusionMode.VOICE_ONLY and "primary_color" not in fields and "primary_color" not in seen_targets:
        mcqs.append(ProductMCQ(question_id="complete_primary_color", target_field="primary_color", purpose="complete_catalog", options=["Brown", "Gold", "Red", "Multicolor"], allow_custom_input=True, required=False))

    return mcqs
```
- Notice how `required` drives `needs_seller_review` in `fuser.py` and `resolver.py`: conflicts (`required=True`) and missing `seller_cost_inr` (`required=True`) block review clearance, while missing weight/color (`required=False`) are optional helpful prompts!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — 1 Unresolved Material Conflict + Missing Price
| Step | Line(s) | Branch | Emitted MCQ | `required` |
| :---: | :---: | :--- | :--- | :---: |
| 1 | `212–239` | Unresolved `conflict_material_family` | `resolve_conflict_material_family` | `True` |
| 2 | `242–259` | `"seller_cost_inr"` missing | `complete_seller_cost_inr` | `True` |
| 3 | `261–278` | `"dimensions"` present | Skipped | — |
| 4 | `280` | `fusion_mode == FULL_MULTIMODAL` | Skipped (`primary_color` only for `VOICE_ONLY`) | — |

#### Edge Case — Conflict Already Resolved
| Step | Line(s) | Branch | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `213–214` | `c.resolved == True` | Conflict MCQ omitted | Seller already answered it |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L5.1`, `L5.2`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L5.4` (`fuser.py`), `L5.5` (`resolver.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Defaulting `use_voice` vs defaulting `use_vision`:* For artisan crafts, sellers know what physical material/weight they're shipping better than a studio photo—yet OCR weight mismatches should arguably warn loudly rather than pre-selecting the voice value!
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Always defaults to `use_voice` even for `conflict_quantity_weight`:** If the printed jar label clearly says `"250 g"` and the seller misspoke `"500 g"`, pre-selecting `use_voice` biases sellers toward shipping mislabeled weights (Legal Metrology risk!).
  2. **Hardcoded price chips (`₹250`, `₹500`, `₹1000`)** regardless of category (a Paithani silk saree costs ₹8,000–₹25,000, not ₹250!).
  3. **No `max_questions` cap** (unlike System 2's `generate_product_mcqs`, though max here is 4 + 3 = 7).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"How should `default_option_id` vary by `conflict_type`?"*
     **A:** For physical labels (`quantity_weight` from OCR), defaulting to `photo/label` reduces Legal Metrology errors; for subjective/hidden attributes (`material_family` like solid brass vs plated), defaulting to `seller_voice` reflects ground-truth seller knowledge.
  2. **Q:** *"Why separate `required=True` vs `required=False` on generated MCQs?"*
     **A:** `required=True` gates publishing (`needs_seller_review`) on critical blockers (unresolved conflicts, missing price), while `required=False` lets sellers skip optional specs without abandoning listing creation.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Pass `fusion_mode=FusionMode.VISION_ONLY`, `fields={}`, `contradictions=[]` to `generate_clarification_mcqs()`—verify `complete_primary_color` is NOT emitted, while `complete_seller_cost_inr` (`required=True`) and `complete_weight_or_dimensions` (`required=False`) ARE emitted.
- **Rebuild-From-Scratch Target:** Update conflict MCQ default logic so `quantity_weight` defaults to `"use_vision"` while material/category defaults to `"use_voice"`, and scale price chips by `domain_code`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `generate_clarification_mcqs` check `fusion_mode == FusionMode.VOICE_ONLY` before asking for `primary_color`?
   <details><summary>Reveal Answer</summary>If Vision ran (`VISION_ONLY` or `FULL_MULTIMODAL`), Vision already provides `primary_color`; only `VOICE_ONLY` without a spoken color lacks it.</details>
2. **Code-Trace:** If `fields` has `"dimensions": "10x8 inch"` and NO `"weight_or_quantity"`, is `complete_weight_or_dimensions` emitted?
   <details><summary>Reveal Answer</summary>No—line 261 requires *both* `"weight_or_quantity" not in fields` AND `"dimensions" not in fields`.</details>
3. **Production Failure:** A seller accidentally says `"1 kg"` for a `"250 g"` pickle jar. Which option does the UI pre-select?
   <details><summary>Reveal Answer</summary>`"use_voice"` (`"1 kg"`), because line 234 hardcodes `default_option_id="use_voice"` for every conflict type.</details>

---
### v3.1 Surgical Code Sync (`system4/contradiction_detector.py`, Line 271)

```python
# Line 271 (OCR label weight beats verbal estimate by default)
                default_option_id="use_vision" if c.conflict_type == "quantity_weight" else "use_voice",
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Printed net-weight label conflicts (`quantity_weight`) now default to `"use_vision"` rather than blindly preferring a spoken estimate.

