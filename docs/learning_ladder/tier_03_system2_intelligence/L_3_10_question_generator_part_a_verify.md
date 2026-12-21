# Level 3.10 — Question Generator Part A: Verification MCQs (`system2/question_generator.py`, Lines 1–244)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.10 — Question Generator Part A: Seller Verification MCQs`
- **Strict Prerequisites:** `L3.1` (`ProductMCQ`, `QuestionOption`, `ProductIntelligenceOutput`), `L3.9` (`TaxonomyGroundingResult`)
- **Exact Source Scope:** `system2/question_generator.py` Part A (`Lines 1–252` — verification MCQs including seals preservation)
- **What You Will Own After This Level:**
  1. Explain how `purpose="verify_prediction"` MCQs turn uncertain AI fields into **1-tap mobile confirmations** pre-selected with Gemma 4 / SigLIP's prediction (`default_option_id`).
  2. Trace the exact trigger rules for all 4 verification builders (category, material purity, single-vs-set composition, certification seals).
  3. Spot subtle UX/data-integrity flaws (`_build_verify_composition_mcq` fires on ALL sets/multipacks, `options` list silently truncates at `limit`).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Small artisans hate typing long e-commerce forms on tiny smartphone keyboards. Part A acts like a **polite assistant tapping the seller on the shoulder** with *only* the uncertain questions that actually matter for **that** product, with its best guess already pre-highlighted:
- *"Confirm the right ONDC category"* (only if confidence `< 0.85` or flagged!).
- *"Confirm the primary material / purity"* (crucial for brass vs brass-plated alloy, pure silk vs art silk!).
- *"Are buyers ordering everything pictured together or 1 piece?"* (prevents angry returns on matched sets!).
- *"Select valid authenticity seals included"* (`Silk Mark`, `FSSAI`, `GI Tag`, etc.).

If the AI is already sure and a seal isn't relevant, that question is **skipped**—zero fluff!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Case-Insensitive Deduplication While Preserving Order:** Using `seen_low = set()` plus an `ordered: List[str]` puts the model's prediction *first* (`opt_1`), avoids duplicate choices (`"Brass"` vs `"brass"`), and enforces Pydantic's `min_length=2` invariant by appending `"Other / Specify"` if fewer than 2 options exist.
- **Pre-Selected Defaults (`is_model_prediction=True`, `default_option_id`):** UX pattern that cuts seller effort from "read & pick" to "glance & tap Next" when AI is right—while flagging `verify_prediction` distinctly from `complete_catalog` (non-visual info).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `_MATERIAL_CHOICES_BY_FAMILY`: dict mapping 8 material families (`Metal`, `Textile`, `Clay_Ceramic`, `Wood`, `Stone`, `Leather`, `Glass`, `Natural_Fiber`) → 2–5 realistic Indian craft material purity options.
- `_build_options_with_default(candidates, predicted_value=None, limit=5) -> Tuple[List[QuestionOption], Optional[str]]`.
- Each builder returns `Optional[ProductMCQ]` (`None` when the question is unnecessary).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Option Builder (`_build_options_with_default`)
```python
# Lines 39–88
def _slug_option(idx: int) -> str:
    return f"opt_{idx + 1}"

def _build_options_with_default(candidates, predicted_value=None, limit=5):
    ordered = []
    pred_clean = (predicted_value or "").strip()
    seen_low = set()
    if pred_clean:
        ordered.append(pred_clean)
        seen_low.add(pred_clean.lower())
    for c in candidates:
        c_clean = str(c).strip()
        low = c_clean.lower()
        if not c_clean or low in seen_low:
            continue
        ordered.append(c_clean)
        seen_low.add(low)
        if len(ordered) >= limit:
            break
    if len(ordered) < 2:
        ordered.append("Other / Specify")
    ...
    # constructs QuestionOption(option_id, label, value, is_model_prediction) and captures default_id
```
- **Lines 48–64:** Guarantees `pred_clean` is always `opt_1` (unless empty), never duplicates case-insensitively, and stops at `limit`.
- **Lines 66–67:** Prevents Pydantic `ValidationError` on `ProductMCQ.options` (`min_length=2`).

#### The 4 `verify_prediction` Builders
```python
# Lines 91–243 (trigger conditions)
# 1. _build_verify_category_mcq (91–119)
needs_cat = "ondc_taxonomy.category" in review_set or float(output.ondc_taxonomy.confidence) < 0.85
# Options = [Gemma pred "Category — Subcategory"] + SigLIP stage1_priors (limit=4)

# 2. _build_verify_material_mcq (122–154)
flagged = (
    "material" in review_blob
    or float(primary_mat.confidence) < 0.85
    or (
        primary_mat.material_family in ("Metal", "Textile")
        and not output.text_and_seals.certification_seals
        and float(primary_mat.confidence) < 0.94
    )
)
# Options = _MATERIAL_CHOICES_BY_FAMILY[family] with predicted material pre-selected (limit=5)

# 3. _build_verify_composition_mcq (157–188)
if comp not in (CompositionType.MATCHED_SET, CompositionType.MULTIPACK):
    return None
# Fixed 3 options: single_item / matched_set / multipack (allow_custom_input=False)

# 4. _build_verify_seals_mcq (191–243)
relevant = (
    seals.has_visible_text or bool(seals.certification_seals)
    or seals.needs_highres_label_crop or "saree" in cat_low
    or "pickle" in sub_low or output.ondc_taxonomy.domain_code == ONDCDomainCode.GROCERY
)
# Domain-specific base_opts:
#   GROCERY/pickle -> ["FSSAI", "GI Tag", "Organic India", "No Certification Logo"]
#   FASHION        -> ["Silk Mark", "Handloom Mark", "GI Tag", "No Certification Seal"]
#   Other          -> ["GI Tag", "BIS Hallmark", "Handicraft Mark", "No Certification Seal"]
# allow_multiple=True, allow_custom_input=False, required=False
```
- **Lines 129–133:** Smart domain-specific purity rule! Brass vs brass-plated and pure silk vs art silk cannot be reliably told apart from a smartphone photo without a seal—so the threshold is stricter (`0.94` instead of `0.85`)!
- **Lines 230–231:** If *no* seal was detected, pre-selects the last option (`"No Certification Seal"` / `"No Certification Logo"`).

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Unstamped Brass Bowl (`confidence=0.90`, `matched_set`)
| Step | Line(s) | Builder | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `94` | `_build_verify_category_mcq` | `None` | `0.90 >= 0.85` & not flagged |
| 2 | `129–133` | `_build_verify_material_mcq` | Returns MCQ (`Brass`, `Copper`, `Bell Metal`...) | `Metal` + no seal + `0.90 < 0.94` |
| 3 | `159` | `_build_verify_composition_mcq` | Returns MCQ (3 options, `matched_set` default) | Prevents single-vs-set listing errors |
| 4 | `195` | `_build_verify_seals_mcq` | `None` | No visible text, not saree/food |

#### Edge / Subtle Path — `verify_category` Limit Cutoff & `Paper_Bamboo` Material
| Step | Line(s) | Builder | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `137–140` | `material_family="Paper_Bamboo"` | Falls back to generic `["Natural Handcrafted Material", "Blended / Composite Material"]` | Missing key in `_MATERIAL_CHOICES_BY_FAMILY`! |
| 2 | `215–227` | Detected seal `"Handicraft Mark"` on a `FASHION` saree | `is_pred=False` for all options, defaults to `"No Certification Seal"`! | Detected seal isn't in `FASHION` `base_opts` and isn't dynamically appended |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1`, `L3.9` (`TaxonomyGroundingResult`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L3.11` (`question_generator.py` Part B — `generate_product_mcqs`, `apply_mcq_answers`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Deterministic rule-based MCQ builders vs calling Gemma 4 a second time to write questions:* Zero extra GPU latency, predictable UI option IDs (`verify_category`, `verify_primary_material`) that map deterministically back into `ProductIntelligenceOutput` in Part B!
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Bug in `_build_verify_seals_mcq` (lines 215–231):** If a detected seal isn't inside the 4 hardcoded `base_opts` (e.g., `"Silk Mark"` next to a pickle jar—the exact `tag3` cross-card case!), it is silently **omitted** from the options and `"No Certification Logo"` is pre-selected!
  2. **Missing `"Paper_Bamboo"` key** in `_MATERIAL_CHOICES_BY_FAMILY` (despite `SYSTEM2_PROMPT` listing `"Paper_Bamboo"` as a valid family!).
  3. **Substring check on `review_blob` (line 125):** Matches `"material"` anywhere inside dot-paths.
  4. **Silent `limit=5` early break (line 63):** If `pred_clean` is `"Golden Brass"` (not equal to `"Brass"`), `opt_1` takes a slot and drops the 5th family option (`"Silver / German Silver"`).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why raise the material-confirmation confidence bar from `0.85` to `0.94` for unstamped `Metal` and `Textile` products?"*
     **A:** Surface-level vision models cannot reliably distinguish solid brass from brass-plated alloy, or pure Mulberry silk from art silk/viscose, without a certification mark. Mislabeling purity causes customer returns and legal disputes—so asking a 1-tap seller confirmation has very high ROI.
  2. **Q:** *"Why use deterministic `question_id` strings instead of LLM-generated free-form questions?"*
     **A:** Deterministic IDs decouple the frontend UI from model phrasing, enable analytics tracking (which questions sellers override most), and let `apply_mcq_answers()` update exact schema paths safely with zero re-inference.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Pass a `GROCERY` pickle jar with `certification_seals=["FSSAI", "Silk Mark"]` to `_build_verify_seals_mcq()`. Verify `"Silk Mark"` vanishes from the MCQ options!
- **Rebuild-From-Scratch Target:** Rewrite `_build_verify_seals_mcq()` so any detected seal not already in `base_opts` is preserved (up to Pydantic's `max_length=6`) instead of silently dropped.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `_build_verify_category_mcq` include `grounding.stage1_priors` in its MCQ options?
   <details><summary>Reveal Answer</summary>It surfaces SigLIP's top alternative ONDC categories as realistic 1-tap fallback choices when Gemma 4's prediction is uncertain.</details>
2. **Code-Trace:** If `comp == CompositionType.PRODUCT_WITH_PACKAGING`, what does `_build_verify_composition_mcq` return?
   <details><summary>Reveal Answer</summary>`None`—line 159 only emits the question for `MATCHED_SET` and `MULTIPACK`.</details>
3. **Production Failure:** A bamboo basket (`material_family="Paper_Bamboo"`) triggers material verification (`confidence=0.60`). What options does the seller see?
   <details><summary>Reveal Answer</summary>The generic fallback `["Natural Handcrafted Material", "Blended / Composite Material"]` (plus the model's prediction as `opt_1`), because `"Paper_Bamboo"` is missing from `_MATERIAL_CHOICES_BY_FAMILY`.</details>

---
### v3.1 Surgical Code Sync (`system2/question_generator.py`, Lines 214–228)

```python
# Lines 214-228 (preserve detected seals outside base_opts, capped at 6 options)
    detected = [s.strip() for s in seals.certification_seals if s and s.strip()]
    detected_low = {s.lower() for s in detected}
    merged_opts: List[str] = list(base_opts)
    for seal_name in detected:
        if seal_name.lower() not in {o.lower() for o in merged_opts} and len(merged_opts) < 6:
            merged_opts.insert(max(0, len(merged_opts) - 1), seal_name)
    ...
        is_pred = seal_name.lower() in detected_low
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Valid detected seals not listed in `base_opts` (e.g., `"Handloom Mark"` on an unexpected domain) are now inserted right before `"No Certification Seal"` (up to 6 total options) with case-insensitive matching.

