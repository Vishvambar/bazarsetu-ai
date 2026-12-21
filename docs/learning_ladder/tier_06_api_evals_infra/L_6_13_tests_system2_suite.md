# Level 6.13 — System 2 Test Suite: Engine, Eval, Steps 5–6 & GPU 1 Concurrency

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.13 — System 2 Offline Test Suite & Concurrency Verification`
- **Strict Prerequisites:** `L3.1`–`L3.11`, `L6.5`, `L6.10`
- **Exact Source Scope:**
  - `eval/test_system2_engine.py` (**Lines 1–256**)
  - `eval/test_system2_eval.py` (**Lines 1–201**)
  - `eval/test_system2_steps5_6.py` (**Lines 1–289**)
  - `eval/test_system2_api_concurrency.py` (**Lines 1–242**)
- **What You Will Own After This Level:**
  1. Explain how **all of System 2** (Gemma 4 prompt/wire parsing, 12-gate eval harness, SigLIP priors, duplicate search, label escalation, MCQs, AND GPU 1 concurrency locking) is verified **100% offline with zero GPU**.
  2. Trace the exact `max_in_flight == 1` concurrency proof inside `System2ApiConcurrencyTests`.
  3. Identify subtle test gaps (mocked `completion_fn` hiding live `llama.cpp` kwarg bugs, `assertTrue("prod_2" in returned_ids or "prod_esc" in returned_ids)`).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
You can't wait 20 minutes to spin up a Kaggle T4 GPU every time you edit a line of System 2 Python! These 4 test files form a **flight simulator**:
- **`test_system2_engine.py`:** Tests image tile math (`% 48 == 0`), `$ref`-free tool schemas, thought-tag stripping, compact wire coercion (`"Copper" → "Orange"`, `"polished" → "glossy"`), and multi-view base64 messages.
- **`test_system2_eval.py`:** Tests the grader itself! Runs a **perfect oracle** (must PASS all 12 gates) and a **noisy hallucinator** (must FAIL!) plus checks `golden_dataset.jsonl` ↔ `dataset_manifest.json` alignment.
- **`test_system2_steps5_6.py`:** Tests SigLIP caching (`text_calls["count"] == 1`), `RET16→RET15` gateway export, saree domain-lock override, disk-persisted duplicate search, 960px label escalation merge, and zero-fluff product-specific MCQs.
- **`test_system2_api_concurrency.py`:** Fires **4 overlapping HTTP requests at once** (`prod_1`, `prod_2`, `prod_esc`, duplicate `prod_1`) and proves mathematically that **`max_in_flight == 1`** on GPU 1!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`unittest.IsolatedAsyncioTestCase`:** Standard-library base class running `asyncSetUp`, `async def test_*`, and `asyncTearDown` inside a fresh isolated `asyncio` event loop per test.
- **Proof-by-High-Water-Mark (`max_in_flight`):** Wrap the fake LLM call with a `threading.Lock`-guarded `in_flight` counter + `time.sleep(0.05)`. If *ever* two threads entered GPU 1 simultaneously, `max_in_flight` would hit `>= 2` and fail `assertEqual(state["max_in_flight"], 1)`!
- **Testing the Evaluator (Meta-Testing):** Always feed both an *oracle* (must pass) and a *corrupted* predictor (must fail) to any eval harness so a broken always-True gate can never slip through.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
Run all 4 offline with zero GPU / network:
```bash
python3 -m unittest eval/test_system2_engine.py eval/test_system2_eval.py eval/test_system2_steps5_6.py eval/test_system2_api_concurrency.py
```

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

1. **`eval/test_system2_engine.py` (Lines 93–256):**
   - `test_patch_alignment_multiples_of_48`: checks 4 sizes (`1200×1200`, `1024×572`, `896×1200`).
   - `test_tool_definition_matches_pydantic_schema`: asserts zero `$defs`/`$ref` and English-only `product_identity` (no `catalog_title_hi`/`description_hi`).
   - `test_extract_payload_handles_tool_calls_and_thought_fallback`: covers `tool_calls` JSON string AND `<|channel>thought\n<channel|>```json...````.
   - `test_engine_predict_multiview_mock_and_tensor_split_config`: locks `main_gpu=1`, `tensor_split=[0.0, 1.0]`, `use_tools=False`, tests `"Copper"→"Orange"` and `"polished"→"glossy"`, verifies no `tools`/`tool_choice` sent.
   - `test_compact_wire_normalization_matches_locked_contract`: end-to-end flat JSON → `ProductIntelligenceOutput`.

2. **`eval/test_system2_eval.py` (Lines 25–201):**
   - `test_json_schema_export_and_gateway_translation`: checks `HOME_DECOR.to_gateway_domain(False/True)` (`RET16` / `RET15`).
   - `test_golden_dataset_aligns_with_manifest`: asserts all `43` products & `golden_views` match `dataset_manifest.json` 1:1.
   - `test_oracle_mock_clears_all_release_gates`: verifies `all_gates_passed=True`, `0` hallucinations, `0.0%` FP, `100.0%` seal recall.
   - `test_false_positive_review_and_seal_hallucination_fail_gates`: verifies simulated crash + fake `"Silk Mark"` + 100% review trigger fails gates.

3. **`eval/test_system2_steps5_6.py` (Lines 66–289):**
   - `test_step5_zero_shot_priors_domain_lock_and_low_conf_review`: checks `text_calls["count"] == 1` (proving caching!), exemplar blending, and saree `RET16→RET12` lock + review flag.
   - `test_step6_duplicate_index_and_highres_label_escalation`: checks JSON index reload persistence, `should_escalate_label`, `960px` patch-aligned crop, and full merge (`GI Tag` + `FSSAI`, `"Aai Kitchen"`, `needs_highres_label_crop=False`).
   - `test_product_specific_zero_fluff_mcqs_and_answer_application`: checks Saree vs Ambiguous Brass Bowls MCQs + `apply_mcq_answers` clearing `needs_seller_review`.
   - `test_extract_feature_tensor_supports_tensor_and_pooling_output`: tests `BaseModelOutputWithPooling`-like `SimpleNamespace(pooler_output=t)`.

4. **`eval/test_system2_api_concurrency.py` (Lines 45–242):**
   - `asyncSetUp` / `asyncTearDown` cleanly save and restore `CONFIG.storage_root` AND all 4 `api_server.*` globals!
   - `test_concurrent_analyze_serializes_gpu1_and_runs_escalation_and_search`: asserts `r1_dup["deduplicated"] == True`, `max_in_flight == 1`, `calls == 4` (3 normal + 1 escalation for `prod_esc`), `export_domain_code == "ONDC:RET15"`, MCQ verification persistence via `/verify/prod_esc`, and `/search-duplicates` excluding `prod_1` itself!

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Concurrency Proof Trace
| Step | Line(s) | Event | Counter State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `156–174` | `asyncio.gather(prod_1, prod_2, prod_esc, prod_1_dup)` | 3 queued, 1 deduplicated | In-flight dedup works |
| 2 | `102–140` | `fake_completion` sleeps `50ms` each | `in_flight` cycles `0→1→0` × 4 | `gpu1_lock` enforces `max_in_flight == 1` |
| 3 | `204–207` | Final assertions | `max_in_flight==1`, `calls==4` | Strict serialization + 1 escalation verified |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.1`–`L3.11`, `L6.5`, `L6.10`.
- **Who Uses This Brick Next (Forward Pointer Only):** Pre-merge CI / local regression verification.

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`test_system2_eval.py` expects `43` records**, while our earlier `wc -l eval/golden_dataset.jsonl` showed `44` lines (1 trailing blank/comment line—`load_golden_records` skips blank/comment lines cleanly).
  2. **No negative test for System 2 retry loop (`attempt 0` bad JSON → `attempt 1` recovery) in `test_system2_engine.py`!**
  3. **No test for `seals: "Silk Mark"` bare-string bug or `Sandalwood Box` domain/category mismatch**—which is why those real bugs survived!
  4. **`test_system2_api_concurrency.py` asserts `state["max_in_flight"] == 1`, using `time.sleep(0.05)`**—works well inside threadpool, though `threading.Barrier` or checking `overlap` isn't used.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"How do you deterministically prove in a unit test that an async lock prevents two GPU calls from overlapping?"*
     **A:** Inject a mocked GPU callable holding a `threading.Lock`-protected `in_flight` counter (`+=1`, `max_in_flight = max(...)`, `sleep(0.05)`, `-=1` in `finally`), fire overlapping requests via `asyncio.gather()`, and assert `max_in_flight == 1` and total `calls == expected`.
  2. **Q:** *"Why is meta-testing `evaluate_pipeline()` with both an oracle predictor and a noisy hallucinator valuable?"*
     **A:** It guards against silent bugs in the grading script itself—such as inverted comparison operators (`>` vs `<`), missing failure aggregation, or broken JSONL schema parsing.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Temporarily comment out nothing on disk—instead in a quick Python one-liner verify that running `python3 -m unittest eval/test_system2_engine.py` passes offline, and notice how adding a bare `test` for `normalize_wire_payload({"seals": "Silk Mark"}, ...)` would immediately expose `L3.4`'s bug!
- **Rebuild-From-Scratch Target:** Write a unit test verifying `System2Engine.predict()` recovers on attempt 1 when attempt 0 returns truncated JSON, asserting attempt 1 uses `temperature == 0.0`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `System2ApiConcurrencyTests` subclass `unittest.IsolatedAsyncioTestCase` instead of `unittest.TestCase`?
   <details><summary>Reveal Answer</summary>It creates a fresh `asyncio` event loop per test method, allowing native `async def test_*` methods and `await asyncio.gather(...)` calls with clean `asyncSetUp`/`asyncTearDown`.</details>
2. **Code-Trace:** In `test_concurrent_analyze_serializes_gpu1_and_runs_escalation_and_search`, why does `state["calls"]` equal `4` instead of `3` or `5`?
   <details><summary>Reveal Answer</summary>1 duplicate for `prod_1` is deduplicated (`0` calls); `prod_1`, `prod_2`, and `prod_esc` run 1 initial pass each (`3` calls); and `prod_esc` triggers 1 high-res label escalation pass (`+1` = `4` total).</details>
3. **Production Failure:** A developer removes `async with gpu1_lock:` in `api/server.py` (leaving `system2_executor(max_workers=1)`). Would `test_concurrent_analyze_serializes_gpu1_and_runs_escalation_and_search` still pass?
   <details><summary>Reveal Answer</summary>Yes! `system2_executor` has `max_workers=1`, providing a second defense-in-depth serialization layer. Removing *both* would push `max_in_flight >= 2` and crash live `llama.cpp`.</details>

