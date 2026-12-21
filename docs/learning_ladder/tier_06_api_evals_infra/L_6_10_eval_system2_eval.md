# Level 6.10 — System 2 Release Gate Evaluation Harness (`eval/system2_eval.py`)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.10 — System 2 12-Gate Evaluation Harness (eval/system2_eval.py)`
- **Strict Prerequisites:** `L3.1` (`ProductIntelligenceOutput`)
- **Exact Source Scope:** `eval/system2_eval.py` (`Lines 1–293` — `RELEASE_GATES`, `load_golden_records`, `evaluate_pipeline`, `check_release_gates`)
- **What You Will Own After This Level:**
  1. Explain all **12 quantitative release gates** (schema `100%`, domain `>=95%`, color/scale/composition `>=90%`, material/craft/seal recall `>=85%`, review trigger recall `>=75%`, review FP `<=20%`, **zero** seal hallucinations `==0`, `p95 <= 8500 ms`).
  2. Understand why **zero-hallucination certification seals** (`seal_hallucination_count == 0`) is treated as a hard legal/trust blocker.
  3. Spot real metric-denominator bugs when a predictor throws exceptions or fails schema validation!

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Before shipping any prompt tweak or new Gemma 4 quant to real artisans, you run it through a **strict 12-subject final exam** across all 43 golden products (`eval/golden_dataset.jsonl`). Scoring well on average isn't enough: if the model invents even **1 fake `Silk Mark` or `GI Tag`** anywhere across 43 products, OR runs slower than `8.5 s` at the 95th percentile, the entire build **fails** (`all_gates_passed = False`).

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Asymmetric Safety Metrics:**
  - *Review Trigger Recall (`>= 75%`):* Catches genuinely ambiguous items needing human help.
  - *Review False-Positive Rate (`<= 20%`):* Stops the model from lazily flagging *everything* for human review just to ace recall! (Recall + FP balance prevents reward hacking!)
  - *Seal Precision (`hallucination_count == 0`):* Fake certification badges carry legal/fraud liability in India—zero tolerance!
- **Percentiles (`np.percentile(latencies_ms, 95)`):** Tracks `p50` (median) and `p95` (worst 1-in-20 latency)—far more honest than mean latency.
- **JSONL Format (`golden_dataset.jsonl`):** One self-contained JSON record per line (streaming-friendly, git-diff friendly, supports `#` comment lines).

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `RELEASE_GATES`: dict of 12 exact threshold values.
- `load_golden_records(dataset_path) -> List[Dict[str, Any]]`.
- `evaluate_pipeline(dataset_path, predict_fn, limit=None, progress=False) -> Dict[str, Any]` — returns all 13 computed metrics + `failures`, `attribute_mismatches`, and `all_gates_passed: bool`.
- `check_release_gates(report) -> bool`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

- **Lines 25–38 (`RELEASE_GATES`):** All 12 strict thresholds locking quality + speed together.
- **Lines 41–48 (`load_golden_records`):** Ignores blank lines and `#` comments.
- **Lines 51–233 (`evaluate_pipeline`):**
  - Supports `--limit` smoke runs and live per-item stdout progress logging.
  - Wraps `predict_fn(pid, row["views"])` and `ProductIntelligenceOutput.model_validate(raw_out)` cleanly in `try/except`, still recording latency on failures!
  - Exact case-insensitive comparisons for `primary_color_family`, `primary_material_family`, `craft_techniques`, and `certification_seals`.
  - Tracks **per-field `attribute_mismatches`** (`color`, `scale`, `composition`, `material`, `craft`) separately from hard `failures` (`domain`, `review`, `seals`, `exceptions`, `schema`) so engineers debug systematically!
  - Uses `max(1, counts["..."])` to avoid `ZeroDivisionError` when `--limit 3` contains zero ambiguous items or zero seals (defaulting `seal_recall_pct = 100.0` if `seal_expected_total == 0`).
- **Lines 236–250 (`check_release_gates`):** Logical `AND` across all 12 gates.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Oracle Predictor Over All 43 Products
| Step | Line(s) | Metric | Value | Gate |
| :---: | :---: | :--- | :---: | :---: |
| 1 | `104–189` | Schema / Domain / Color / Scale / Comp / Material / Craft | `100%` | PASS |
| 2 | `159–171` | Review Recall / False Positive | `100%` / `0%` | PASS |
| 3 | `173–191` | Seal Recall / Hallucinations | `100%` / `0` | PASS |
| 4 | `226–227` | `p95_latency_ms` | `<< 8500` | PASS (`all_gates_passed=True`) |

#### Failure / Distortion Path — `--limit 2` & Predictor Crashes on 1 Item
| Step | Line(s) | Behavior | Result | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `101–103` | Exception on `metalware1` | Skips `review` & `seal` checks, divides `review_expected` by `max(1, 0) = 1` | `review_trigger_recall_pct` becomes **`0.0%`**, failing gate even if non-ambiguous! |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1` (`ProductIntelligenceOutput`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.11` (`run_system2_kaggle_eval.py`), `L6.13` (`test_system2_eval.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Zero-denominator quirk on `--limit`:** `seal_expected_total == 0` gracefully defaults to `100.0`, while `review_expected == 0` divides `0 / max(1, 0) = 0.0%` (always fails `>= 75%`!).
  2. **Per-product hallucination count instead of per-seal count (line 188):** If one product hallucinates *three* fake seals, `counts["seal_hallucinations"]` increments by `1` (still fails `<= 0` gate, just slightly misleading count).
  3. **Doesn't check `catalog_title_en` / `description_en` quality** or **domain-specific `subcategory` accuracy**—only `domain_code`!
  4. **Tiny eval dataset (`N = 43`):** 1 single product = `2.3%` swing! Plus `SYSTEM2_PROMPT` was tuned directly against these 43 items (need a blind unseen holdout set!).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why must `review_trigger_recall_pct >= 75%` ALWAYS be paired with `review_false_positive_pct <= 20%`?"*
     **A:** Without a false-positive ceiling, a trivial model that flags *every single product* for seller review hits `100%` recall while destroying UX and creating manual review fatigue.
  2. **Q:** *"With `N = 43` products, why is a 100% passing score on `golden_dataset.jsonl` NOT sufficient proof of production readiness?"*
     **A:** Statistical variance is high (±1 item = ±2.3%), and iteratively editing `SYSTEM2_PROMPT` on the same 43 items leaks test-set details into the prompt. You need a larger, stratified, untouched holdout set before general availability.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Check line 213–217 by running `evaluate_pipeline(golden_path, oracle_fn, limit=2)`—watch `review_trigger_recall_pct` evaluate to `0.0` (so `all_gates_passed=False`!) even though the first 2 metalware items aren't ambiguous!
- **Rebuild-From-Scratch Target:** Add a clean `confidence_interval` (Wilson 95% CI) printout and handle `review_expected == 0` identically to `seal_expected_total == 0`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why is `seal_hallucination_count_max` strictly `0` while `material_accuracy_pct` allows `>= 85%`?
   <details><summary>Reveal Answer</summary>Material guesses can be confirmed/corrected by sellers with a 1-tap MCQ, whereas falsely claiming an official government certification (`Silk Mark`, `GI Tag`, `FSSAI`, `BIS Hallmark`) exposes the platform to legal liability and severe buyer distrust.</details>
2. **Code-Trace:** If `metalware1` returns `"seals": ["Silk Mark", "GI Tag"]` when ground truth expects `[]`, what does `counts["seal_hallucinations"]` increase by?
   <details><summary>Reveal Answer</summary>`1` (counted per product, line 188)—not `2`.</details>
3. **Production Failure:** A team optimizes latency on `p50` down to `4s`, forgetting `p95`. What happens inside `check_release_gates` if 3 of 43 items take `11s`?
   <details><summary>Reveal Answer</summary>`p95_latency_ms` exceeds `8500.0 ms`, so `all_gates_passed` returns `False`.</details>

---
### v3.1 Surgical Code Sync (`eval/system2_eval.py`, Lines 219–278)

```python
# Lines 219-241 (zero-denominator honesty + label_coverage)
        "review_trigger_recall_pct": (
            round(100.0 * counts["review_triggered_hits"] / counts["review_expected"], 2)
            if counts["review_expected"] > 0
            else None
        ),
        "review_false_positive_pct": (
            round(100.0 * counts["review_false_positives"] / counts["clear_expected"], 2)
            if counts["clear_expected"] > 0
            else None
        ),
        "seal_recall_pct": (
            round(100.0 * counts["seal_hits"] / counts["seal_expected_total"], 2)
            if counts["seal_expected_total"] > 0
            else None
        ),
        "label_coverage": {
            "total_samples": n,
            "schema_valid_count": counts["schema_valid"],
            "craft_labeled_count": counts["craft_total"],
            "review_expected_count": counts["review_expected"],
            "clear_expected_count": counts["clear_expected"],
            "seal_expected_count": counts["seal_expected_total"],
        },
```
- **FIXED:** `check_release_gates` treats `None` metrics as not-evaluated instead of failing with fake `0.0` or passing with fake `100.0`.

