# Level 3.8 — Taxonomy Grounder Part A: Curated ONDC Leaf Catalog (`system2/taxonomy_grounder.py`, Lines 1–281)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.8 — Taxonomy Grounder Part A: Curated ONDC Leaf Catalog`
- **Strict Prerequisites:** `L3.1` (`ONDCDomainCode`, `ProductIntelligenceOutput`), `L3.2` (`SigLIPEncoder`)
- **Exact Source Scope:** `system2/taxonomy_grounder.py` (**Lines 1–281**) — `REVIEW_CONFIDENCE_THRESHOLD`, `ONDCLeafEntry`, `CURATED_ONDC_LEAVES` (all 21 ONDC leaves across `RET16`, `RET12`, `RET10`), `_TEXTILE_KEYWORDS`, `_FOOD_KEYWORDS`, `PriorCandidate`, `TaxonomyGroundingResult`.
- **What You Will Own After This Level:**
  1. Explain the exact **21-leaf curated ONDC craft taxonomy** (`14 RET16`, `6 RET12`, `1 RET10`) and how each leaf bundles lexical aliases *plus* a zero-shot SigLIP text prompt.
  2. Understand why **Day-1 zero-shot text priors** solve the cold-start catalog problem (zero labeled seller images needed on day 1!).
  3. Spot real taxonomy coverage gaps (small catalog, overlapping alias risks, keyword false positives).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Gemma 4 is smart, but left unsupervised it invents slightly different category spellings (`"Brassware"`, `"Metal Crafts"`, `"Metalware"`), which breaks marketplace search filters!

Part A is the **official ONDC shelf directory** printed in advance—listing the 21 legal shelves across Home Decor/Crafts (`RET16`), Fashion/Handloom (`RET12`), and Grocery/Food (`RET10`). Each shelf card carries:
- Its exact `category`, `subcategory`, and Legal Metrology `generic_name`.
- Common artisan synonyms (`aliases`: `"tambat kalash"`, `"chappal"`, `"achar"`).
- A clean English sentence (`prompt_text`) so SigLIP can recognize photos on **Day 1 before a single verified seller photo exists**.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`@dataclass(frozen=True)`:** Makes every `ONDCLeafEntry` **immutable** (read-only after creation) and hashable—safe to share as a global module-level `Tuple[ONDCLeafEntry, ...]`.
- **Zero-Shot Prompt Engineering (`"a studio product photo of ..."`):** Vision-language encoders like SigLIP match photos much better against domain-matched templates (`"a studio product photo of ..."`) than bare labels like `"Kalash"`.
- **Lexical Guardrail Tuples (`_TEXTILE_KEYWORDS`, `_FOOD_KEYWORDS`):** Fast deterministic safety net catching catastrophic domain swaps (e.g., classifying a Silk Saree under `RET16 Home Decor` instead of `RET12 Fashion`).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `REVIEW_CONFIDENCE_THRESHOLD = 0.75`
- `ONDCLeafEntry` (frozen dataclass): `leaf_id`, `domain_code: ONDCDomainCode`, `category`, `subcategory`, `generic_name`, `prompt_phrase`, `aliases: Tuple[str, ...]`, `@property prompt_text`.
- `CURATED_ONDC_LEAVES`: immutable `Tuple` of **21** leaves (`14 RET16`, `6 RET12`, `1 RET10`).
- `PriorCandidate`: `leaf_id`, `domain_code: str`, `category`, `subcategory`, `score: float`.
- `TaxonomyGroundingResult`: `output: ProductIntelligenceOutput`, `matched_leaf: ONDCLeafEntry`, `export_domain_code: str`, `stage1_priors: List[PriorCandidate]`, `image_embedding: Optional[np.ndarray]`, `review_flagged_by_grounder: bool`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Leaf Schema & `CURATED_ONDC_LEAVES`
```python
# Lines 29–46
REVIEW_CONFIDENCE_THRESHOLD = 0.75

@dataclass(frozen=True)
class ONDCLeafEntry:
    leaf_id: str
    domain_code: ONDCDomainCode
    category: str
    subcategory: str
    generic_name: str
    prompt_phrase: str
    aliases: Tuple[str, ...] = ()

    @property
    def prompt_text(self) -> str:
        return f"a studio product photo of {self.prompt_phrase}"
```
- **Lines 47–240 (`CURATED_ONDC_LEAVES`):** Complete 21-leaf directory:
  - **`ONDC:RET16` (14 leaves — internal crafts/home decor, exportable as `RET15`):**
    1. `ret16_copper_kalash` — Metalware / Hammered Copper Kalash
    2. `ret16_brass_kalash` — Metalware / Hammered Brass Kalash
    3. `ret16_brass_urli` — Metalware / Polished Brass Urli Bowl
    4. `ret16_metal_tumbler` — Metalware / Carved Metal Tumbler
    5. `ret16_dhokra_figurine` — Metalware / Dhokra Cast Metal Figurine
    6. `ret16_brass_samai` — Metalware / Brass Peacock Samai Lamp
    7. `ret16_metal_bud_vase` — Metalware / Engraved Brass Bud Vases
    8. `ret16_terracotta_diya` — Pottery & Claycraft / Terracotta Oil Diyas
    9. `ret16_terracotta_flask` — Pottery & Claycraft / Terracotta Water Flask
    10. `ret16_ceramic_mug_bowl` — Pottery & Claycraft / Glazed Ceramic Tableware
    11. `ret16_ceramic_cane_vase` — Pottery & Claycraft / Ceramic & Cane Vase
    12. `ret16_wood_carved` — Woodcraft / Hand-Carved Wooden Decor
    13. `ret16_warli_tray` — Woodcraft / Warli Painted Wooden Serving Tray
    14. `ret16_stone_decor` — Home Decor / Hand-Painted Stone & Decor *(note commit `4e6950d` explicitly fixed alias overlap here!)*
  - **`ONDC:RET12` (6 leaves — fashion, handloom, footwear):**
    15. `ret12_paithani_saree` — Sarees / Paithani Silk Saree
    16. `ret12_striped_saree` — Sarees / Striped Handloom Saree
    17. `ret12_cotton_dhoti` — Ethnic Wear / Handloom Cotton Dhoti
    18. `ret12_kurta_set` — Ethnic Wear / Embroidered Kurta Set
    19. `ret12_handloom_fabric` — Fabrics / Handloom Woven Fabric
    20. `ret12_kolhapuri_footwear` — Footwear / Kolhapuri Leather Chappals
  - **`ONDC:RET10` (1 leaf — packaged food):**
    21. `ret10_mango_pickle` — Packaged Food / Artisanal Mango Pickle

#### Keyword Safety Tuples & Result Dataclasses
```python
# Lines 242–281
_TEXTILE_KEYWORDS = (
    "saree", "sari", "paithani", "kurta", "dupatta", "dhoti", "veshti",
    "kaftan", "shawl", "fabric", "handloom", "silk", "linen", "chappal", "footwear", "sandal",
)
_FOOD_KEYWORDS = ("pickle", "achar", "food", "honey", "spice", "masala", "jam")

@dataclass
class PriorCandidate:
    leaf_id: str
    domain_code: str
    category: str
    subcategory: str
    score: float

@dataclass
class TaxonomyGroundingResult:
    output: ProductIntelligenceOutput
    matched_leaf: ONDCLeafEntry
    export_domain_code: str
    stage1_priors: List[PriorCandidate]
    image_embedding: Optional[np.ndarray] = None
    review_flagged_by_grounder: bool = False
```
- **Lines 242–260:** Substring guardrails used in Part B (`L3.9`) to enforce `RET10`/`RET12` domain consistency.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Checking Leaf Prompt Generation
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `47–55` | `CURATED_ONDC_LEAVES[0].prompt_text` | `"a studio product photo of a hand-hammered copper kalash ceremonial pot"` | SigLIP-ready template |
| 2 | `47–240` | `len(CURATED_ONDC_LEAVES)` | `21` | Covers core craft splits |

#### Edge Case — Substring Keyword Collision
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `242` | `"silk"` inside `"Silk-Finish Brass Idol"` or `"sari"` inside `"anniversary"`! | Substring match triggers `_TEXTILE_KEYWORDS`! | Part B uses `tok in blob` (no `\b` word boundary!) |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1` (`ONDCDomainCode`, `ProductIntelligenceOutput`), `L3.2` (`SigLIPEncoder`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L3.9` (`taxonomy_grounder.py` Part B), `L3.10`–`L3.11` (`question_generator.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Curated in-code leaf catalog vs live ONDC spreadsheet ingestion:* Fast, immutable, version-controlled in Git, and zero runtime parsing bugs during MVP—with an obvious path to load from DB/JSON later.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Substring hazard in `_TEXTILE_KEYWORDS` / `_FOOD_KEYWORDS`:** `"sari"` matches `"rosary"`/`"anniversary"`? No, wait—`"sandal"` matches **`"sandalwood"`** (a woodcraft idol/box forced into `ONDC:RET12 Fashion`!) and `"food"` matches `"seafood"` or `"non-food"`. Real bug!
  2. **Very narrow catalog (21 leaves):** Real marketplace onboarding includes jewellery (`BPC`/fashion), paintings, leather bags, spices, toys, etc.—currently unmatched items get coerced to one of these 21 craft leaves!
  3. **Hardcoded product-specific leaves (`ret10_mango_pickle`):** Should be generalized to `"pickles_and_preserves"` before shipping beyond demo data.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"How does `"a studio product photo of {phrase}"` improve SigLIP zero-shot accuracy compared to embedding raw category names?"*
     **A:** Pretrained vision-language models see image captions during training, not bare taxonomy tokens. Wrapping labels in a descriptive prompt template closes the domain gap between text embeddings and white-background studio product photos.
  2. **Q:** *"What bug happens if you guard categories using `any(tok in blob for tok in _TEXTILE_KEYWORDS)` with `'sandal'` inside `_TEXTILE_KEYWORDS`?"*
     **A:** `"sandalwood carving"` or `"sandalwood incense"` contains the substring `"sandal"`, causing a woodcraft/decor product (`RET16`) to be misclassified as `ONDC:RET12` (Fashion/Footwear)! Always use regex word boundaries (`\b...\b`).

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Check `any(t in "hand carved sandalwood box" for t in _TEXTILE_KEYWORDS)` in Python—confirm it returns `True`!
- **Rebuild-From-Scratch Target:** Move `CURATED_ONDC_LEAVES` into a typed JSON file loader with validation (unique `leaf_id`, non-empty aliases, regex word-boundary keywords).

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why is `ONDCLeafEntry` declared with `@dataclass(frozen=True)`?
   <details><summary>Reveal Answer</summary>It guarantees the global 21-leaf taxonomy cannot be accidentally mutated at runtime by any request handler or thread.</details>
2. **Code-Trace:** How many leaves belong to `ONDC:RET10`, `ONDC:RET12`, and `ONDC:RET16`?
   <details><summary>Reveal Answer</summary>1 (`RET10`), 6 (`RET12`), and 14 (`RET16`) = 21 total.</details>
3. **Production Failure:** A seller uploads a `"Sandalwood Carved Box"`. Which keyword guard misfires?
   <details><summary>Reveal Answer</summary>`"sandal"` inside `_TEXTILE_KEYWORDS` matches as a substring of `"sandalwood"`, forcing the box toward `ONDC:RET12` (Fashion).</details>

