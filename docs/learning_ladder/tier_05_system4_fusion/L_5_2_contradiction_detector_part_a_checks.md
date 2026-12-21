# Level 5.2 — Contradiction Detector Part A: Cross-Modal Conflict Checks (`system4/contradiction_detector.py`, Lines 1–205)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 5.2 — Contradiction Detector Part A: 4 Deterministic Checks`
- **Strict Prerequisites:** `L3.1` (`ProductIntelligenceOutput`), `L4.1` (`VoiceIntelligenceOutput`), `L4.5` (`parse_weight_or_quantity`), `L5.1` (`ContradictionRecord`)
- **Exact Source Scope:** `system4/contradiction_detector.py` Part A (`Lines 1–235` — identity/color/material/weight conflict checks)
- **What You Will Own After This Level:**
  1. Trace all **4 deterministic cross-modal conflict checks** (color family, material family, weight/quantity vs OCR snippets with `>15%` tolerance, category/identity group mismatch).
  2. Understand why **no LLM self-verification** is used here (predictable, auditable, zero hallucinated agreements, `< 1 ms` CPU latency).
  3. Catch real subtle bugs (`brass` vs `copper` both map to `"Metal"` → NO conflict flagged!, `set & set` masking mixed-material conflicts, `1` vs `0.0` division guard).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Never ask an AI to grade its own homework! When Vision (`system2`) and Voice (`system3`) finish inspecting the same product, Part A is a **strict referee checking 4 facts side by side**:
1. **Color family:** Did the photo look `"Gold"` while the seller said `"Red"`? (`medium` severity — indoor lighting can occasionally shift hues!)
2. **Material family:** Did the photo look like `"Metal"` while the seller said `"Wood"`? (`high` severity!)
3. **Quantity / Weight:** Does the jar's printed label (`"500g"`) disagree with the seller's voice (`"1 kg"`) by more than **15%**? (`high` severity!)
4. **Category / Identity:** Did the photo look like a `"saree"` (`textile_apparel`) while the seller described a `"brass diya"` (`metalware` / `pottery_clay`)? (`high` severity — maybe they uploaded the wrong photo!)

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Set Intersection Comparison (`not (set_a & set_b)`):** Checks if there is **any overlap** between modalities—so a red-and-gold saree won't trigger a false conflict just because the seller mentioned only `"gold"` (matching a secondary color!).
- **Relative Tolerance Check (`abs(a - b) / max(a, 1.0) > 0.15`):** Exact equality (`a != b`) is too brittle for handmade weights (`"500g"` vs `"520g"`). Allowing 15% slack catches real mismatches (`250g` vs `500g` = 100%, `500g` vs `1kg` = 100%) while ignoring tiny rounding differences.
- **Reusing System 3's Parser (`parse_weight_or_quantity`):** Calling `L4.5` on System 2's `visible_text_snippets` guarantees apples-to-apples gram normalization on both sides!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `detect_contradictions(s2: ProductIntelligenceOutput, s3: VoiceIntelligenceOutput) -> List[ContradictionRecord]` (0 to 4 records).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Canonical Lookup Tables & Helpers
```python
# Lines 17–98 (key structure)
_VOICE_COLOR_TO_FAMILY = { "red": "Red", "crimson": "Red", ..., "cream": "Beige", "multicolor": "Multicolor" }
_MATERIAL_TO_FAMILY = { "terracotta": "Clay_Ceramic", ..., "brass": "Metal", "copper": "Metal", ..., "cane": "Natural_Fiber" }
_CRAFT_TYPE_GROUPS = {
    "textile_apparel": {"saree", "sari", "kurta", ..., "chappal"},
    "pottery_clay": {"diya", "pot", "matka", "vase", "kalash", "terracotta", "clay", "ceramic", "kulhad"},
    "metalware": {"urli", "bell", "ghanti", "lamp", "samai", "brass", "copper", "idol", "statue", "katori", "bowl"},
    "woodcraft": {"box", "tray", "toy", "wooden", "wood", "carving", "frame"},
    "food_packaged": {"pickle", "achar", "papad", "honey", "spice", "masala", "jam", "jar"},
}

def _map_material_family(name: str) -> Optional[str]:
    lowered = name.strip().lower()
    if lowered in _MATERIAL_TO_FAMILY: return _MATERIAL_TO_FAMILY[lowered]
    for kw, fam in _MATERIAL_TO_FAMILY.items():
        if kw in lowered: return fam
    return None

def _infer_identity_group(text: str) -> Optional[str]:
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    for group, kws in _CRAFT_TYPE_GROUPS.items():
        if tokens & kws: return group
    return None
```
- **Line 75 vs 76 (`"bowl"` / `"kalash"` / `"vase"` overlap):** `"kalash"` maps to `pottery_clay` even for a **Copper Kalash** (checked *before* `metalware` in dict iteration order!).

#### The 4 Conflict Checks (`detect_contradictions`)
```python
# Lines 100–203
def detect_contradictions(s2, s3) -> List[ContradictionRecord]:
    conflicts = []

    # 1. Color family conflict (medium severity)
    vision_all_families = {s2.color_profile.primary_color.standard_family} | {c.standard_family for c in s2.color_profile.secondary_colors}
    voice_color_families = [_VOICE_COLOR_TO_FAMILY[c.strip().lower()] for c in s3.colors if c.strip().lower() in _VOICE_COLOR_TO_FAMILY]
    if voice_color_families and not (set(voice_color_families) & vision_all_families):
        conflicts.append(ContradictionRecord(conflict_id="conflict_color_family", field_name="primary_color", conflict_type="color_family", severity="medium", ...))

    # 2. Material family conflict (high severity)
    vision_families = {m.material_family for m in s2.materials if m.material_family}
    voice_families = {fam for m in s3.materials if (fam := _map_material_family(m)) is not None}
    if vision_families and voice_families and not (vision_families & voice_families):
        conflicts.append(ContradictionRecord(conflict_id="conflict_material_family", field_name="materials", conflict_type="material_family", severity="high", ...))

    # 3. Quantity / weight conflict vs OCR visible_text_snippets (high severity, >15% diff)
    if s3.weight_or_quantity and s3.weight_or_quantity.normalized_grams is not None:
        voice_grams = s3.weight_or_quantity.normalized_grams
        for snippet in s2.text_and_seals.visible_text_snippets:
            ocr_qty = parse_weight_or_quantity(snippet)
            if ocr_qty and ocr_qty.normalized_grams is not None:
                diff_ratio = abs(ocr_qty.normalized_grams - voice_grams) / max(ocr_qty.normalized_grams, 1.0)
                if diff_ratio > 0.15:
                    conflicts.append(ContradictionRecord(conflict_id="conflict_quantity_weight", field_name="weight_or_quantity", conflict_type="quantity_weight", severity="high", ...))
                    break

    # 4. Category / product identity mismatch (high severity)
    if s3.product_name:
        vision_text = f"{s2.ondc_taxonomy.category} {s2.ondc_taxonomy.subcategory} {s2.product_identity.apparent_product}"
        v_group = _infer_identity_group(vision_text)
        s_group = _infer_identity_group(s3.product_name)
        if v_group and s_group and v_group != s_group:
            conflicts.append(ContradictionRecord(conflict_id="conflict_category_identity", field_name="product_name", conflict_type="category_identity", severity="high", ...))

    return conflicts
```

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Conflict Detected (Label `"500 g"` vs Voice `"1 kg"`, Clay vs Brass)
| Step | Line(s) | Check | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `107–128` | Color: Vision `Brown`, Voice `["Brown"]` | No conflict | Sets intersect |
| 2 | `131–152` | Material: Vision `Clay_Ceramic`, Voice `Metal` (`"Brass"`) | **`conflict_material_family`** (`high`) | Disjoint families |
| 3 | `155–176` | Weight: OCR `500g`, Voice `1000g` | `diff_ratio = 500/500 = 1.0 > 0.15` → **`conflict_quantity_weight`** (`high`) | Major label mismatch |
| 4 | `179–201` | Identity: `pottery_clay` vs `metalware` | **`conflict_category_identity`** (`high`) | Likely wrong photo attached |

#### Subtle False-Positive / False-Negative Paths
| Step | Line(s) | Scenario | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `131–137` | Vision `"Copper"`, Voice `"Brass"` | **NO conflict!** | Both map to `"Metal"` (family-level check misses specific-metal mismatches!) |
| 2 | `179–191` | Vision `"Metalware Copper Kalash"`, Voice `"Copper Kalash"` | `v_group="pottery_clay"`, `s_group="pottery_clay"` | Both hit `"kalash"` first (consistent only by accident!) |
| 3 | `180` | Vision `"Metalware Brass Kalash"`, Voice `"Brass Idol"` | **`conflict_category_identity` (FALSE POSITIVE!)** | `"kalash"` hits `pottery_clay` before `metalware`, while `"idol"` hits `metalware`! |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1`, `L4.1`, `L4.5` (`parse_weight_or_quantity`), `L5.1` (`ContradictionRecord`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L5.3` (`contradiction_detector.py` Part B), `L5.4` (`fuser.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Deterministic cross-modal rules vs asking Gemma 4 "do these conflict?":* LLMs suffer from sycophancy bias and nondeterminism; pure Python rules execute in `< 0.2 ms`, never hallucinate, and give exact reproducible `diff_ratio` audit explanations.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Real false-positive bug on `"Copper Kalash"` / `"Brass Kalash"` (lines 75–76 & 92–97):** `_CRAFT_TYPE_GROUPS` puts `"kalash"` inside `pottery_clay` *before* `metalware`—and `_infer_identity_group` returns the **first** matching group! So `"Brass Kalash"` vs `"Brass Idol"` falsely triggers `conflict_category_identity`!
  2. **Family-only material check misses Copper vs Brass, Silk vs Cotton, Gold vs Brass-plated:** Because `"brass"` and `"copper"` both map to `"Metal"`, `"silk"` and `"cotton"` both map to `"Textile"`.
  3. **Substring check in `_map_material_family` (line 87):** `"paper"` matches `"wallpaper"`, `"iron"` matches `"ironed cotton"`.
  4. **Stops after first weight snippet (`break` at line 176):** Fine for 1 net-weight label, could miss a secondary mismatch if snippet 0 was `"100 g free"`.
  5. **No `color` case-mismatch guard on `vision_all_families`:** If Vision returns `"gold"` (lowercase) and `_VOICE_COLOR_TO_FAMILY` maps to `"Gold"` (Title), set intersection fails falsely!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why shouldn't you use an LLM to verify conflicts between Vision and Voice outputs?"*
     **A:** It adds latency/cost and introduces nondeterministic sycophancy (LLMs rationalize conflicting inputs together instead of flagging them). Deterministic rules give hard guarantees, exact math (`>15%` weight delta), and zero regression risk.
  2. **Q:** *"How do you fix the `Brass Kalash` vs `Brass Idol` false-positive bug in `_infer_identity_group()`?"*
     **A:** Return a **set** of matching groups (not just the first dict key!), check `not (v_groups & s_groups)` instead of `v_group != s_group`, and remove ambiguous dual-material nouns (`"kalash"`, `"vase"`, `"bowl"`) from single-material buckets!

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Call `_infer_identity_group("Metalware Brass Kalash")` vs `_infer_identity_group("Brass Idol")` in Python and confirm they return **`"pottery_clay"`** vs **`"metalware"`**—triggering a false high-severity conflict!
- **Rebuild-From-Scratch Target:** Rewrite `_infer_identity_group` to return `Set[str]` and compare overlap (`not (v_groups & s_groups)`), plus add a case-normalized color comparison.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does Check #1 (`color_family`) have `severity="medium"` while Checks #2–#4 have `severity="high"`?
   <details><summary>Reveal Answer</summary>Lighting casts and subjective naming (e.g., bronze vs brown vs gold) cause benign color disagreements, whereas wrong material, wrong net weight (`>15%`), or wrong product category cause returns, trust loss, or Legal Metrology violations.</details>
2. **Code-Trace:** Vision OCR snippet says `"500 g"`, seller voice says `"550 g"`. Does `conflict_quantity_weight` fire?
   <details><summary>Reveal Answer</summary>No—`abs(500 - 550) / max(500, 1.0) = 0.10 <= 0.15`, within the 15% tolerance band.</details>
3. **Production Failure:** A seller records `"This is pure silk"` while Vision says `"Pure Cotton"` (`material_family="Textile"`). Does `conflict_material_family` trigger?
   <details><summary>Reveal Answer</summary>No! Check #2 only compares broad `material_family` sets (`{"Textile"} & {"Textile"}`), missing high-stakes sub-material purity clashes like silk vs cotton or brass vs copper.</details>

---
### v3.1 Surgical Code Sync (`system4/contradiction_detector.py`, Lines 92–186 & 220–231)

```python
# Lines 92-107 (multi-group identity + sub-material conflict table)
def _infer_identity_groups(text: str) -> Set[str]:
    tokens = set(re.findall(r"[a-z]+", text.lower()))
    return {group for group, kws in _CRAFT_TYPE_GROUPS.items() if tokens & kws}

def _infer_identity_group(text: str) -> Optional[str]:
    groups = sorted(_infer_identity_groups(text))
    return groups[0] if groups else None

_SUB_MATERIAL_CONFLICT_GROUPS = (
    ({"copper"}, {"brass", "bronze", "silver", "steel"}),
    ({"brass"}, {"copper", "silver", "steel"}),
    ({"silk"}, {"cotton", "linen", "polyester", "viscose"}),
    ({"cotton"}, {"silk", "wool"}),
)

# Lines 118-127 (case-normalized color family comparison)
    vision_all_families = {vision_primary.strip().lower()} | {
        c.standard_family.strip().lower() for c in s2.color_profile.secondary_colors
    }
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Multi-group set intersection (`not (v_groups & s_groups)`) stops `"Brass Kalash"` vs `"Brass Idol"` from firing a false `conflict_category_identity`.
- **FIXED:** High-stakes sub-material pairs inside the same broad family (`copper` vs `brass`, `silk` vs `cotton`) now trigger `conflict_material_family` (`severity="high"`).
- **FIXED:** Color family matching is case-normalized.

