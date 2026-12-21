# Level 3.9 — Taxonomy Grounder Part B: Two-Stage Grounding Engine (`system2/taxonomy_grounder.py`, Lines 282–485)


---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.9 — Taxonomy Grounder Part B: Two-Stage Grounding Engine`
- **Strict Prerequisites:** `L3.8` (`CURATED_ONDC_LEAVES`, keyword tuples, result dataclasses)
- **Exact Source Scope:** `system2/taxonomy_grounder.py` Part B (`Lines 289–492` — `TaxonomyGrounder` priors, dictionary match & `ground()`)
- **What You Will Own After This Level:**
  1. Trace **Stage 1** (SigLIP zero-shot text priors + `70/30` blended verified seller image exemplars) and **Stage 2** (weighted lexical scoring + domain consistency guard + confidence penalty + seller-review flagging).
  2. Understand how **confidence calibration** (`min(base_conf, 0.72)` and `min(grounded_conf, 0.70)`) forces uncertain items into `audit_telemetry.needs_seller_review`.
  3. Spot real bugs (`_seller_exemplars` in-memory only, `ground()` returning `image_embedding` for reuse in `VisualDuplicateIndex`, category overwritten cleanly while `subcategory` is NOT!).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Part B is the **two-person verification desk** right after Gemma 4 finishes looking at a product photo:
1. **Stage 1 (SigLIP librarian on GPU 0):** Ranks the top 3 closest ONDC shelves from the photo alone—mixing its built-in text understanding (`70%`) with real verified seller examples collected over time (`30%`).
2. **Stage 2 (Rule clerk):** Matches Gemma 4's words against the 21 legal ONDC shelf cards, checks that textile/food keywords agree with the domain code, penalizes confidence if Gemma and the dictionary/SigLIP disagree, and attaches a yellow sticky note (`"ondc_taxonomy.category"`) whenever confidence dips below `0.75`.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **70/30 Zero-Shot + Few-Shot Hybrid Prior:**
  `score = 0.70 * text_sim + 0.30 * max_exemplar_sim`
  Starts working with zero labeled images (`text_sim`), and smoothly gets sharper as verified artisan products are added via `add_seller_exemplar()`.
- **Precomputing Static Text Embeddings (`_text_priors`):** Embedding the 21 static prompt strings happens **once** under a lock (`(21, 768) float32`). Every product request only encodes the single image (`(768,)`) and computes one tiny matrix-vector multiply `np.dot(text_mat, image_embedding)`.
- **Agreement Penalty:** Multiplying `base_conf * 0.85` when the dictionary's best leaf disagrees with SigLIP's top-2 domains lowers confidence below `0.75` on borderline cases—automatically routing them to human confirmation!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `TaxonomyGrounder(encoder=None, leaves=CURATED_ONDC_LEAVES, preload_priors=False)`
- `precompute_text_priors() -> (len(leaves), 768) float32`
- `compute_stage1_priors(image_source=None, image_embedding=None, top_k=3) -> Tuple[List[PriorCandidate], (768,) float32]`
- `ground(output, front_image_path=None, image_embedding=None, translate_home_decor_for_gateway=False, compute_priors=True) -> TaxonomyGroundingResult`

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Prior Precomputation & Stage 1 Scoring
```python
# Lines 300–351
    def precompute_text_priors(self) -> np.ndarray:
        with self._lock:
            if self._text_priors is not None:
                return self._text_priors
            prompts = [leaf.prompt_text for leaf in self.leaves]
            self._text_priors = self.encoder.encode_texts(prompts)
            return self._text_priors

    def add_seller_exemplar(self, leaf_id: str, embedding: np.ndarray) -> None:
        normed = l2_normalize(np.asarray(embedding, dtype=np.float32))
        with self._lock:
            self._seller_exemplars.setdefault(leaf_id, []).append(normed)

    def compute_stage1_priors(self, image_source=None, image_embedding=None, top_k=3):
        if image_embedding is None:
            if image_source is None:
                raise ValueError("Either image_source or image_embedding is required for Stage 1 priors.")
            image_embedding = self.encoder.encode_image(image_source)
        else:
            image_embedding = l2_normalize(image_embedding)

        text_mat = self.precompute_text_priors()
        text_sims = np.dot(text_mat, image_embedding)

        candidates = []
        for idx, leaf in enumerate(self.leaves):
            score = float(text_sims[idx])
            exemplars = self._seller_exemplars.get(leaf.leaf_id)
            if exemplars:
                ex_mat = np.stack(exemplars, axis=0)
                ex_sim = float(np.max(np.dot(ex_mat, image_embedding)))
                score = 0.70 * score + 0.30 * ex_sim
            candidates.append(PriorCandidate(leaf_id=leaf.leaf_id, domain_code=leaf.domain_code.value, category=leaf.category, subcategory=leaf.subcategory, score=round(score, 4)))
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:top_k], image_embedding
```
- Notice `compute_stage1_priors` returns `image_embedding` so `api/server.py` passes it directly to `VisualDuplicateIndex.index_and_search()` without running SigLIP twice!

#### Stage 2 Dictionary Matching (`_find_best_dictionary_leaf`)
```python
# Lines 353–402
    def _find_best_dictionary_leaf(self, pred, priors):
        raw_cat = pred.ondc_taxonomy.category.lower()
        raw_sub = pred.ondc_taxonomy.subcategory.lower()
        raw_gen = pred.ondc_taxonomy.generic_name.lower()
        raw_title = pred.product_identity.apparent_product.lower()
        haystack = f"{raw_cat} {raw_sub} {raw_gen} {raw_title}"

        best_leaf = self.leaves[0]
        best_score = -1.0
        for leaf in self.leaves:
            score = 0.0
            if leaf.domain_code == pred.ondc_taxonomy.domain_code: score += 1.0
            if leaf.category.lower() == raw_cat: score += 2.0
            if leaf.subcategory.lower() == raw_sub: score += 4.0
            for alias in leaf.aliases:
                if alias in haystack: score += 3.0
            leaf_tokens = set(leaf.subcategory.lower().replace("&", " ").split()) | set(leaf.category.lower().replace("&", " ").split())
            pred_tokens = set(haystack.replace("&", " ").split())
            score += 0.8 * len(leaf_tokens & pred_tokens)
            if score > best_score:
                best_score = score
                best_leaf = leaf

        if best_score < 1.5 and priors:
            for leaf in self.leaves:
                if leaf.leaf_id == priors[0].leaf_id:
                    best_leaf = leaf
                    break

        prior_agreement = 1.0
        if priors:
            top_domains = {p.domain_code for p in priors[:2]}
            if best_leaf.domain_code.value in top_domains:
                prior_agreement = 1.0
            elif priors[0].score > 0.25:
                prior_agreement = 0.85
        return best_leaf, prior_agreement
```
- Clear scoring hierarchy: exact subcategory (`+4.0`) > alias substring (`+3.0`, stacks per alias!) > exact category (`+2.0`) > domain match (`+1.0`) > token overlap (`+0.8` per token).
- Fallback: if lexical matching is weak (`< 1.5`), defer directly to SigLIP's top-1 visual prior (`priors[0]`).
- Penalty: if `best_leaf`'s domain isn't in SigLIP's top-2 domains and SigLIP is reasonably confident (`> 0.25`), return `prior_agreement = 0.85`.

#### Full `ground()` Reconciliation
```python
# Lines 404–485
    def ground(self, output, front_image_path=None, image_embedding=None, translate_home_decor_for_gateway=False, compute_priors=True):
        priors, emb = [], image_embedding
        if compute_priors and (front_image_path is not None or image_embedding is not None):
            priors, emb = self.compute_stage1_priors(image_source=front_image_path, image_embedding=image_embedding, top_k=3)

        matched_leaf, prior_agreement = self._find_best_dictionary_leaf(output, priors)
        blob = " ".join([output.product_identity.apparent_product, output.ondc_taxonomy.category, output.ondc_taxonomy.subcategory]).lower()

        domain_consistent = True
        resolved_domain = matched_leaf.domain_code
        if any(tok in blob for tok in _FOOD_KEYWORDS):
            if resolved_domain != ONDCDomainCode.GROCERY:
                domain_consistent = False; resolved_domain = ONDCDomainCode.GROCERY
        elif any(tok in blob for tok in _TEXTILE_KEYWORDS):
            if resolved_domain != ONDCDomainCode.FASHION:
                domain_consistent = False; resolved_domain = ONDCDomainCode.FASHION

        base_conf = float(output.ondc_taxonomy.confidence)
        if output.ondc_taxonomy.domain_code != resolved_domain:
            base_conf = min(base_conf, 0.72)
        grounded_conf = round(max(0.0, min(1.0, base_conf * prior_agreement)), 4)
        if not domain_consistent:
            grounded_conf = min(grounded_conf, 0.70)

        data = output.model_dump()
        data["ondc_taxonomy"]["domain_code"] = resolved_domain.value
        data["ondc_taxonomy"]["category"] = matched_leaf.category
        if not data["ondc_taxonomy"].get("generic_name"):
            data["ondc_taxonomy"]["generic_name"] = matched_leaf.generic_name
        data["ondc_taxonomy"]["confidence"] = grounded_conf

        review_paths = list(data["audit_telemetry"].get("needs_seller_review") or [])
        flagged = False
        if grounded_conf < REVIEW_CONFIDENCE_THRESHOLD:
            if "ondc_taxonomy.category" not in review_paths:
                review_paths.append("ondc_taxonomy.category")
            flagged = True
        data["audit_telemetry"]["needs_seller_review"] = review_paths

        grounded_output = ProductIntelligenceOutput.model_validate(data)
        export_domain = resolved_domain.to_gateway_domain(translate_home_decor=translate_home_decor_for_gateway)
        return TaxonomyGroundingResult(output=grounded_output, matched_leaf=matched_leaf, export_domain_code=export_domain, stage1_priors=priors, image_embedding=emb, review_flagged_by_grounder=flagged)
```
- **Lines 440–446:** Three layers of confidence protection: domain disagreement caps at `0.72`, SigLIP disagreement multiplies by `0.85`, keyword consistency override caps at `0.70`—every one of them drops below `REVIEW_CONFIDENCE_THRESHOLD = 0.75` and automatically appends `"ondc_taxonomy.category"`!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Copper Kalash (Gemma + Dictionary + SigLIP Agree)
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `419` | `compute_stage1_priors` | Top-1 `ret16_copper_kalash (0.31)` | Visual prior agrees |
| 2 | `369–383` | `_find_best_dictionary_leaf` | `ret16_copper_kalash`, `prior_agreement=1.0` | High lexical + domain match |
| 3 | `440–446` | `grounded_conf` | `0.94 * 1.0 = 0.94` | `>= 0.75`, no review flag |
| 4 | `469` | `export_domain_code` (`translate=True`) | `"ONDC:RET15"` | Gateway export translation |

#### Failure / Conflict Path — Gemma Labels Silk Saree as `ONDC:RET16`
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `434–437` | `_TEXTILE_KEYWORDS` matches `"silk"`, `"saree"` | `resolved_domain = ONDC:RET12`, `domain_consistent = False` | Lexical guard overrides wrong domain |
| 2 | `441–446` | Confidence caps | `0.92 → min(0.72) → min(0.70) = 0.70` | Drops below `0.75` |
| 3 | `457–462` | Review flag | Appends `"ondc_taxonomy.category"`, `flagged=True` | Routes to seller verification MCQ |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1`, `L3.2`, `L3.8`.
- **Who Uses This Brick Next (Forward Pointer Only):** `L3.10` (`question_generator.py`), `L6.2` & `L6.5` (`api/server.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Hybrid Gemma + SigLIP + Dictionary vs Gemma alone:* Dual-model agreement cuts silent domain misclassifications dramatically while keeping a smooth upgrade path (`add_seller_exemplar`) as real catalog data grows.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`add_seller_exemplar()` is purely in-memory:** Restarting the server loses every learned exemplar (no disk persistence).
  2. **Overwrites `category` (line 450) but leaves `subcategory` untouched:** When `_TEXTILE_KEYWORDS` overrides a wrong leaf, `category` still comes from `matched_leaf.category` (which could still be `"Woodcraft"` for our `"Sandalwood Box"` bug from `L3.8`!) even though `domain_code` switched to `ONDC:RET12`!
  3. **Hardcoded `0.25` SigLIP threshold (line 398):** SigLIP cosine scores vary significantly across prompt styles; `0.25` isn't calibrated via a validation curve.
  4. **Alias substring scoring double-counts:** If `aliases` has `("copper kalash", "kalash")`, both match and add `+6.0`, biasing toward leaves with more overlapping aliases!
  5. **Lock held across `encode_texts` in `precompute_text_priors()`** is fine, and note `_seller_exemplars` is safely locked in `add_seller_exemplar`, though read *without* lock inside `compute_stage1_priors` (lines 336–338).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why blend zero-shot text priors (0.70) with seller image exemplars (0.30) instead of fine-tuning SigLIP immediately?"*
     **A:** On Day 1 you have near-zero verified artisan photos, so fine-tuning overfits catastrophically. A `70/30` hybrid prior delivers zero-shot recall immediately and incorporates verified visual truth incrementally with zero GPU retraining cost.
  2. **Q:** *"How could a single cross-modal disagreement test catch the `category` vs `domain_code` mismatch on line 450?"*
     **A:** Assert an invariant: `(domain_code, category)` must ALWAYS belong to a valid pair in `CURATED_ONDC_LEAVES`—if a keyword override flips `domain_code` to `RET12`, it must also re-select the best `RET12` leaf rather than keeping a `RET16` `category`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Feed a fake `ProductIntelligenceOutput` with `apparent_product="Sandalwood Carved Box"`, `domain_code="ONDC:RET16"`, `category="Woodcraft"`, `confidence=0.95` into `TaxonomyGrounder().ground(out, compute_priors=False)`. Inspect the output: `domain_code` flips to **`ONDC:RET12`** while `category` stays **`"Woodcraft"`**!
- **Rebuild-From-Scratch Target:** Rewrite `_find_best_dictionary_leaf` using max-alias bonus (instead of sum) and enforcing `(domain_code, category)` invariant consistency after keyword overrides.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `ground()` multiply `base_conf` by `0.85` when SigLIP's top-2 domains disagree with the lexical dictionary match?
   <details><summary>Reveal Answer</summary>It acts as a cross-model disagreement signal—lowering confidence (often below `0.75`) so ambiguous products automatically get flagged for seller MCQ confirmation.</details>
2. **Code-Trace:** If `output.ondc_taxonomy.domain_code` matches `resolved_domain`, `prior_agreement=1.0`, `domain_consistent=True`, and `base_conf=0.74`, what happens to `needs_seller_review`?
   <details><summary>Reveal Answer</summary>`grounded_conf = 0.74 < 0.75`, so `"ondc_taxonomy.category"` is appended to `needs_seller_review` and `review_flagged_by_grounder=True`.</details>
3. **Production Failure:** A developer adds 500 verified seller exemplars using `add_seller_exemplar()`, then restarts the Kaggle API server. How many remain?
   <details><summary>Reveal Answer</summary>Zero—`_seller_exemplars` is an in-memory Python dictionary with no disk persistence.</details>

---
### v3.1 Surgical Code Sync (`system2/taxonomy_grounder.py`, Lines 376–379 & 438–455)

```python
# Line 377 (CRITICAL FIX: word-boundary alias match so "sandal" != "sandalwood")
            for alias in leaf.aliases:
                if re.search(rf"\b{re.escape(alias)}\b", haystack):
                    score += 3.0

# Lines 440-452 (word-token keyword checks + re-select leaf in resolved_domain)
        blob_tokens = set(re.findall(r"[a-z]+", blob))
        if blob_tokens & set(_FOOD_KEYWORDS):
            if resolved_domain != ONDCDomainCode.GROCERY:
                domain_consistent = False
                resolved_domain = ONDCDomainCode.GROCERY
        elif blob_tokens & set(_TEXTILE_KEYWORDS):
            if resolved_domain != ONDCDomainCode.FASHION:
                domain_consistent = False
                resolved_domain = ONDCDomainCode.FASHION
```

#### Updated Audit Status (Section 8 Delta)
- **FIXED:** Both keyword checks **and** dictionary alias matching now enforce word boundaries — verified by `test_system2_hardening_seals_domain_and_word_boundaries` (`"Carved Sandalwood Box"` stays `ONDC:RET16`).
- **FIXED:** When domain override fires, a leaf belonging to `resolved_domain` is re-selected so `(domain_code, category)` stay consistent.

