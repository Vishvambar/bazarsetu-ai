# Level 3.11 — Question Generator Part B: Catalog MCQs & Answer Applier (`system2/question_generator.py`, Lines 245–532)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.11 — Question Generator Part B: Catalog MCQs & Answer Applier`
- **Strict Prerequisites:** `L3.10` (`question_generator.py` Part A)
- **Exact Source Scope:** `system2/question_generator.py` Part B (`Lines 253–545` — product-specific catalog MCQs & `apply_mcq_answers`)
- **What You Will Own After This Level:**
  1. Trace all **8 product-specific catalog branches** (Food → Sarees → Footwear → Ethnic Wear → Fabrics → Diyas → Vessels → Decor) that gather non-visual Legal Metrology & ONDC specs.
  2. Understand how `generate_product_mcqs()` orders (`verify_prediction` first, `complete_catalog` second), deduplicates, and caps total questions at `max_questions=5`.
  3. Trace how `apply_mcq_answers()` mutates predictions back into `ProductIntelligenceOutput` (`confidence=1.0`), clears resolved `needs_seller_review` flags, and splits non-visual answers into `catalog_specs`.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Some marketplace facts are **physically impossible to see in a photo**: Is that mango pickle jar `250g` or `500g`? Does that saree include a blouse piece (`6.2m`)? Is that copper kalash safe for drinking water or display-only?

Part B asks **only** the 1–2 missing questions specific to that exact product (never asking a saree seller for "jar net weight"!), caps the whole flow at 5 quick taps, and writes the seller's answers straight back into the locked product record—promoting seller-confirmed fields to `100%` confidence (`1.0`).

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Mutually Exclusive Priority Routing (`if ... return questions`):** Each category branch returns immediately so a `"silk saree"` never falls into the generic `"fabric"` branch and asks duplicate length questions.
- **Immutability-Style Update (`output.model_dump()` → mutate dict → `model_validate()`):** Never mutates the original Pydantic object in place; guarantees the returned object still satisfies all Pydantic v2 schema invariants (`min_length`, `le=1.0`, valid enums).
- **Non-Visual Extension Dict (`catalog_specs`):** Keeps `ProductIntelligenceOutput` strictly visual/grounded while storing seller-supplied operational fields (`net_quantity`, `shelf_life`, `available_sizes`, `food_safe`) in a separate dict alongside it.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `_build_product_specific_catalog_mcqs(output) -> List[ProductMCQ]` (1 or 2 questions).
- `generate_product_mcqs(output, grounding=None, max_questions=5) -> List[ProductMCQ]`.
- `apply_mcq_answers(output, answers: Dict[str, Any]) -> Tuple[ProductIntelligenceOutput, Dict[str, Any]]`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### The 8 Category-Specific Catalog Branches
```python
# Lines 245–438 (routing order)
blob = f"{cat} {sub} {prod}"
# 1. GROCERY / pickle, achar, honey, food, spice -> food_net_weight, food_shelf_life
# 2. "saree" / "sari" / cat == "sarees"          -> saree_length_blouse, textile_wash_care
# 3. "footwear" / "chappal" / "sandal"           -> footwear_sizes (IND/UK 6..10, allow_multiple=True)
# 4. "kurta"/"dupatta"/"kaftan"/"dhoti"/"veshti" -> dhoti_length OR apparel_sizes (S..XXL, Free Size)
# 5. domain == FASHION or "fabric"               -> fabric_cut_length
# 6. "diya"                                      -> diya_pack_count (Set of 4/6/12/Single)
# 7. "kalash"/"urli"/"handi"/"tumbler"/"mug"/... -> vessel_capacity, vessel_food_safe
# 8. Fallback (Figurines, Lamps, Woodcraft, etc.)-> decor_dimensions (floor_standing/samai vs tabletop)
```
- **Why ordering matters:** Check #2 (`saree`) precedes #5 (`FASHION`), Check #3 (`footwear`) precedes #5 (`FASHION`), and Check #4 (`kurta`/`dhoti`) precedes #5 (`FASHION`)! Note: the same `"sandal"` substring inside `"sandalwood"` seen in `L3.8` strikes again at Branch #3 (asking a woodcarver for shoe sizes IND/UK 6–10!).

#### Ordering, Deduplication & Hard Cap (`generate_product_mcqs`)
```python
# Lines 441–469
def generate_product_mcqs(output, grounding=None, max_questions=5) -> List[ProductMCQ]:
    verify_builders = (
        _build_verify_category_mcq(output, grounding),
        _build_verify_material_mcq(output),
        _build_verify_composition_mcq(output),
        _build_verify_seals_mcq(output),
    )
    ordered = [q for q in verify_builders if q is not None]
    for q in _build_product_specific_catalog_mcqs(output):
        ordered.append(q)

    deduped = []
    seen_ids = set()
    for q in ordered:
        if q.question_id in seen_ids:
            continue
        seen_ids.add(q.question_id)
        deduped.append(q)
        if len(deduped) >= max_questions:
            break
    return deduped
```
- **UX invariant:** Verification questions (`verify_prediction`) always come **first**, followed by catalog completion (`complete_catalog`), hard-capped at `5` questions total.

#### `apply_mcq_answers()` — Writing Seller Truth Back
```python
# Lines 472–532
def apply_mcq_answers(output, answers: Dict[str, Any]):
    data = output.model_dump()
    review_paths = list(data["audit_telemetry"].get("needs_seller_review") or [])
    catalog_specs = {}

    def _clear_review_prefix(prefix: str) -> None:
        nonlocal review_paths
        review_paths = [p for p in review_paths if prefix not in p.lower()]

    for qid, val in answers.items():
        if val is None or val == "":
            continue
        if qid == "verify_category":
            # splits on em-dash "—" into category & subcategory, sets confidence=1.0, clears "ondc_taxonomy"
        elif qid == "verify_primary_material":
            # sets materials[0].material_name, confidence=1.0, clears "material"
        elif qid == "verify_pack_type":
            # updates composition_type ONLY if val in valid CompositionType enum values
        elif qid == "verify_certification_seals":
            # accepts list or scalar, strips "no certification" / "none", sets legib=1.0, crop=False, clears "seals"
        else:
            catalog_specs[qid] = val

    data["audit_telemetry"]["needs_seller_review"] = review_paths
    confirmed = ProductIntelligenceOutput.model_validate(data)
    return confirmed, catalog_specs
```
- **Lines 484–486 (`nonlocal`):** Inner helper updates the enclosing `review_paths` list cleanly.
- **Line 497:** Splits `"Metalware — Hammered Copper Kalash"` on Unicode em-dash `"—"` (matches `_build_verify_category_mcq` format!).
- **Lines 516–521:** Carefully filters out sentinel answers like `"No Certification Seal"` or `"None"` so they are NEVER saved as fake certification badges!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Paithani Saree With Verification + Catalog Answers
| Step | Line(s) | Function / Action | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `273–296` | `_build_product_specific_catalog_mcqs` | `saree_length_blouse`, `textile_wash_care` | Matches Branch #2 (`"saree"`) |
| 2 | `441–469` | `generate_product_mcqs` | Up to 5 MCQs (`verify_*` first, then `saree_*`) | Caps cognitive load |
| 3 | `494–528` | `apply_mcq_answers({"verify_primary_material": "Pure Silk", "saree_length_blouse": "6.2m"})` | `materials[0].confidence=1.0`, `review` cleared of `"material"`, `catalog_specs={"saree_length_blouse": "6.2m"}` | Seller confirmation locked in |

#### Edge / Failure Path — All 4 Verify MCQs Fire + 2 Catalog MCQs = 6 Candidates
| Step | Line(s) | Expression | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `467–468` | `len(deduped) >= max_questions` (`5`) | Drops the 6th MCQ (`textile_wash_care` or `vessel_food_safe`)! | Hard cap silently prioritizes verify over catalog completion |
| 2 | `511–513` | `verify_pack_type="single"` (typo, not `"single_item"`) | Silently ignored (no error, no change!) | Only accepts exact enum values |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1`, `L3.9`, `L3.10`. *(Package re-export: `system2/__init__.py`.)*
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.5` (`api/server.py` `/analyze` & `/verify/{product_id}`), `L6.13` (`test_system2_steps5_6.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Hard cap `max_questions=5` vs showing all missing fields:* High question fatigue causes rural sellers to abandon onboarding; capturing verification + top 1–2 Legal Metrology fields maximizes completion rate.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`verify_category` splits on Unicode em-dash `"—"` (line 496):** If a client sends an ASCII hyphen `"Metalware - Kalash"`, the entire string gets stuffed into `category` and `subcategory` is never updated!
  2. **`verify_category` doesn't update `domain_code`:** If a seller corrects a category from `"Home Decor"` (`RET16`) to `"Sarees — Paithani"` (`RET12`), `ondc_taxonomy.domain_code` stays stuck at `RET16`!
  3. **Substring `"sandal"` bug repeats (line 299):** `"Sandalwood Idol"` triggers `footwear_sizes` (`IND/UK 6..10`)!
  4. **Silent drop of unknown `verify_pack_type` (line 512):** Neither raises `400` nor logs a warning.
  5. **Inconsistent `catalog_specs` key vs `target_field`:** `catalog_specs` stores under `qid` (`"saree_length_blouse"`), NOT `target_field` (`"dimensions"`), forcing callers/UI to know internal question IDs!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why does `apply_mcq_answers()` dump → mutate → re-validate with `ProductIntelligenceOutput.model_validate(data)` instead of mutating fields directly?"*
     **A:** Direct attribute assignment bypasses Pydantic field validators unless `validate_assignment=True` is set, and mutates the caller's object in place (breaking immutability if an error occurs halfway through applying `answers`). Round-tripping through `model_validate` is atomic and enforces every schema invariant.
  2. **Q:** *"Why is storing `answers` by `qid` instead of `target_field` inside `catalog_specs` fragile?"*
     **A:** Downstream mappers (like an ONDC Beckn exporter) expect canonical attributes (`dimensions`, `net_quantity`, `shelf_life`), not UI-specific IDs (`dhoti_length`, `fabric_cut_length`, `saree_length_blouse`). Keying by `target_field` eliminates conditional switch logic in exporters.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Pass `{"verify_category": "Sarees — Paithani Silk Saree"}` to `apply_mcq_answers()` on a `RET16` woodcraft prediction. Observe `category="Sarees"`, `subcategory="Paithani Silk Saree"`, and **`domain_code` still stuck at `ONDC:RET16`**!
- **Rebuild-From-Scratch Target:** Rewrite `apply_mcq_answers()` (Lines 472–532) to handle both `"—"` and `"-"`, sync `domain_code` via `CURATED_ONDC_LEAVES`, and raise `ValueError` on invalid `verify_pack_type`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why are `verify_prediction` MCQs always placed before `complete_catalog` MCQs inside `generate_product_mcqs()`?
   <details><summary>Reveal Answer</summary>Fixing wrong AI predictions (category, material purity, pack count, seals) protects trust and prevents mislistings before collecting optional/secondary Legal Metrology metadata under the 5-question cap.</details>
2. **Code-Trace:** If a seller answers `{"verify_certification_seals": ["No Certification Seal"]}`, what ends up in `text_and_seals.certification_seals`?
   <details><summary>Reveal Answer</summary>`[]` (empty list). Line 519 filters out any string containing `"no certification"` or equal to `"none"`.</details>
3. **Production Failure:** A seller submits `"verify_category": "Sarees - Cotton Saree"` (regular ASCII hyphen instead of em-dash). What happens to `ondc_taxonomy.subcategory`?
   <details><summary>Reveal Answer</summary>It stays unchanged with the old wrong subcategory, while `category` becomes the literal string `"Sarees - Cotton Saree"` (line 501).</details>

---
### v3.1 Surgical Code Sync (`system2/question_generator.py`, Lines 320–321 & 499–511)

```python
# Lines 320-321 (word-boundary check so "sandalwood" never triggers footwear sizes)
    if any(re.search(rf"\b{k}\b", blob) for k in ("footwear", "chappal", "chappals", "sandal", "sandals")):

# Lines 499-511 (accept em-dash OR ASCII hyphen + sync domain_code)
        if qid == "verify_category":
            text = str(val)
            sep = "—" if "—" in text else (" - " if " - " in text else None)
            if sep is not None:
                cat_part, sub_part = [p.strip() for p in text.split(sep, 1)]
                data["ondc_taxonomy"]["category"] = cat_part
                data["ondc_taxonomy"]["subcategory"] = sub_part
                from system2.taxonomy_grounder import CURATED_ONDC_LEAVES
                for leaf in CURATED_ONDC_LEAVES:
                    if leaf.category.lower() == cat_part.lower() or leaf.subcategory.lower() == sub_part.lower():
                        data["ondc_taxonomy"]["domain_code"] = leaf.domain_code.value
                        break
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** `"Carved Sandalwood Box"` no longer triggers footwear size MCQs.
- **FIXED:** `verify_category` handles `" - "` (ASCII hyphen) in addition to `"—"` and syncs `domain_code` from `CURATED_ONDC_LEAVES`.

