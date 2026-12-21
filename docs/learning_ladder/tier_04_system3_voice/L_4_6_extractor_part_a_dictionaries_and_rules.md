# Level 4.6 — Voice Extractor Part A: Dictionaries & Rule-Based Fallback (`system3/extractor.py`, Lines 1–205)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 4.6 — Voice Extractor Part A: EN/HI/MR Rules & ABC`
- **Strict Prerequisites:** `L4.1` (`VoiceIntelligenceOutput`)
- **Exact Source Scope:** `system3/extractor.py` (**Lines 1–205**) — `_MATERIAL_KEYWORDS`, `_COLOR_KEYWORDS`, `compute_missing_fields`, `VoiceExtractor` (ABC), `RuleBasedVoiceExtractor`.
- **What You Will Own After This Level:**
  1. Trace how **zero-GPU, zero-network keyword extraction** handles English, transliterated Hindi/Marathi (`peetal`, `tamba`, `hirva`, `soneri`), and Devanagari (`पीतल`, `तांबा`, `पिवळा`).
  2. Understand the `VoiceExtractor` ABC that makes `RuleBasedVoiceExtractor` and `Gemma4VoiceExtractor` hot-swappable.
  3. Spot real dictionary collisions (`chandi` in BOTH materials and colors, missing `Brass`/`Copper` vs `Clay` substring overlap).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Suppose GPU 1 is busy or turned off on a local laptop, yet an artisan just recorded: *"Handmade terracotta diya, laal mitti, 250 rupaye"*. Part A is the **pocket phrasebook extractor**—it scans the transcript against curated English/Hindi/Marathi material & color tables, grabs the product name from the `"name"` step (or first clause), and lists which important fields are still missing. It runs in **< 0.5 ms** on CPU with zero dependencies!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Lookbehind/Lookahead Word Boundaries (`(?<!\w)...(?!\w)`):** Better than `\b` for mixed Unicode/punctuation matching, preventing `"gold"` from matching `"golden"`? Wait—`"golden"` IS its own entry in `_COLOR_KEYWORDS`, whereas `"red"` won't match `"textured"` or `"hammered"`!
- **Canonical Deduplication:** Mapping both `"peetal"`, `"pital"`, and `"पीतल"` → `"Brass"` with `if canonical not in materials: append` keeps downstream fusion clean regardless of script.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `_MATERIAL_KEYWORDS`: 50 entries mapping EN/HI/MR terms → canonical English material strings.
- `_COLOR_KEYWORDS`: 53 entries mapping EN/HI/MR terms → canonical ONDC color families.
- `compute_missing_fields(output: VoiceIntelligenceOutput) -> List[str]` — checks `product_name`, `materials`, `colors`, `dimensions_or_weight`, `seller_cost_inr`.
- `RuleBasedVoiceExtractor.extract(product_id, transcript, step_transcripts, detected_language=None) -> VoiceIntelligenceOutput`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Keyword Tables & `compute_missing_fields`
```python
# Lines 21–138 (key logic)
_MATERIAL_KEYWORDS = { "terracotta": "Terracotta Clay", "mitti": "Terracotta Clay", ..., "brass": "Brass", "peetal": "Brass", "पीतल": "Brass", ... }
_COLOR_KEYWORDS = { "red": "Red", "laal": "Red", "लाल": "Red", ..., "silver": "Silver", "chandi": "Silver", ... }

def compute_missing_fields(output: VoiceIntelligenceOutput) -> List[str]:
    missing = []
    if not output.product_name: missing.append("product_name")
    if not output.materials: missing.append("materials")
    if not output.colors: missing.append("colors")
    if not output.dimensions and output.weight_or_quantity is None: missing.append("dimensions_or_weight")
    if output.seller_cost_inr is None: missing.append("seller_cost_inr")
    return missing
```
- Notice `"chandi"` and `"silver"` and `"gold"` intentionally appear in **both** dictionaries—because in Indian crafts, saying `"gold saree"` or `"silver tumbler"` describes *either* color OR material!

#### `VoiceExtractor` ABC & `RuleBasedVoiceExtractor`
```python
# Lines 140–205
class VoiceExtractor(ABC):
    name: str = "base"
    @abstractmethod
    def extract(self, product_id, transcript, step_transcripts, detected_language=None) -> VoiceIntelligenceOutput: ...

class RuleBasedVoiceExtractor(VoiceExtractor):
    name = "rule_based"
    def extract(self, product_id, transcript, step_transcripts, detected_language=None) -> VoiceIntelligenceOutput:
        combined_lower = transcript.lower()
        materials = []
        for kw, canonical in _MATERIAL_KEYWORDS.items():
            if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", combined_lower, re.IGNORECASE):
                if canonical not in materials:
                    materials.append(canonical)
        colors = []
        for kw, canonical in _COLOR_KEYWORDS.items():
            if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", combined_lower, re.IGNORECASE):
                if canonical not in colors:
                    colors.append(canonical)

        product_name = None
        if step_transcripts.get("name"):
            raw_name = step_transcripts["name"].strip(" .,!?")
            product_name = raw_name[:80] if raw_name else None
        elif transcript.strip():
            first_clause = re.split(r"[,.\n;]", transcript.strip())[0].strip()
            if first_clause:
                product_name = first_clause[:80]

        out = VoiceIntelligenceOutput(
            product_id=product_id, status="completed", quality_code="OK",
            seller_message="Voice description processed.", quality_gate_mode="pending",
            extractor_used=self.name, detected_language=detected_language,
            transcript=transcript, product_name=product_name, materials=materials, colors=colors,
        )
        out.missing_fields = compute_missing_fields(out)
        return out
```
- **Lines 179–186:** Smart step-label prioritization: if the seller recorded a dedicated `"name"` clip, use that (capped at 80 chars); otherwise slice the first clause before `,`, `.`, `\n`, or `;`.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — `"Handmade terracotta diya, red clay, 500 gram, 2 din, 250 rupaye"`
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `165–170` | Material scan | `["Terracotta Clay", "Clay"]` | Both `"terracotta"` and `"clay"` matched |
| 2 | `172–177` | Color scan | `["Red"]` | `"red"` matched |
| 3 | `183–186` | `first_clause` | `"Handmade terracotta diya"` | No `"name"` step provided |
| 4 | `199` | `compute_missing_fields` | `["dimensions_or_weight", "seller_cost_inr"]` | Filled moments later by `unit_normalizer.py`! |

#### Edge / Failure Path — Negation & Full-Sentence Product Name
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `167` | `"This is NOT leather, it is pure cotton"` | `materials=["Leather", "Cotton"]` | Keyword rules ignore negation! |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L4.1` (`VoiceIntelligenceOutput`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L4.7` (`Gemma4VoiceExtractor` fallback), `L4.8` (`system3/engine.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Keyword extractor behind ABC vs requiring an LLM always:* Ensures System 3 stays 100% functional on CPU-only dev boxes and as a zero-downtime fallback when GPU 1 isn't loaded.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **No negation awareness:** `"not plastic, pure brass"` extracts `"brass"` (and if `"plastic"` were listed, both!).
  2. **Recompiles 103 regexes on every single call (lines 167 & 174):** Minor overhead at low QPS, easy win to precompile once at module load.
  3. **Redundant `["Terracotta Clay", "Clay"]` output:** Saying `"terracotta clay"` matches two separate keys mapping to slightly different strings.
  4. **Missing `"marathi"`/`"hindi"` material terms** like `"tambyacha"` / `"pitalecha"` (inflected Marathi possessive forms!) and `"plastic"`, `"linen"`, `"jute"`, `"cane"`, `"ceramic"` in Hindi/Marathi.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why does `RuleBasedVoiceExtractor` use `(?<!\w)...(?!\w)` instead of simple substring `kw in text`?"*
     **A:** Substring search creates false positives everywhere (`"red"` matches `"hundred"`, `"wood"` matches `"sandalwood"`, `"gold"` matches `"marigold"`). Word-boundary lookarounds restrict matches to standalone tokens.
  2. **Q:** *"When does `RuleBasedVoiceExtractor` fail catastrophically compared to `Gemma4VoiceExtractor`?"*
     **A:** Negations (`"not red, maroon"`), colloquial inflections (`"pitalecha kalash"`), implicit intent (`"I want 500 for this set"`), and noisy free-form descriptions where the first clause isn't actually a product name (`"Namaste madam, this is a brass lamp"`).

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `RuleBasedVoiceExtractor().extract("p1", "Namaste ji, this is pure red and not gold silk saree", {})` and observe `product_name="Namaste ji"` and `colors=["Red", "Gold"]`!
- **Rebuild-From-Scratch Target:** Precompile regexes once at module load and deduplicate `"Clay"` when `"Terracotta Clay"` is already extracted.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why is `"chandi"` present in both `_MATERIAL_KEYWORDS` and `_COLOR_KEYWORDS`?
   <details><summary>Reveal Answer</summary>In Indian retail speech, sellers use `"chandi"` / `"silver"` / `"gold"` to refer both to the metallic color family and to the physical material.</details>
2. **Code-Trace:** If `step_transcripts={"name": "Paithani Saree."}` and `transcript="Hello world, red silk"`, what is `product_name`?
   <details><summary>Reveal Answer</summary>`"Paithani Saree"` — line 179 prioritizes `step_transcripts["name"]` and strips `" .,!?"`.</details>
3. **Production Failure:** A seller says `"This is NOT black, it is deep blue"`. What does `RuleBasedVoiceExtractor` return in `colors`?
   <details><summary>Reveal Answer</summary>`["Black", "Blue"]` — keyword regexes have no negation handling.</details>

