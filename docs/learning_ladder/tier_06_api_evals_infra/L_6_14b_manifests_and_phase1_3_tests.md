# Level 6.14b — Evaluation Manifests & Phase 1–3 Regression Suite

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.14b — Separate Evaluation Manifests & End-to-End Regression Tests`
- **Strict Prerequisites:** `L1.6`, `L6.0a`, `L6.0b`, `L6.6b`, `L6.7`, `L6.8`, `L6.10`
- **Exact Source Scope:**
  - `eval/manifests/segmentation_manifest.json`
  - `eval/manifests/visual_attributes_manifest.json`
  - `eval/manifests/voice_wer_manifest.json`
  - `eval/test_phase1_phase2_phase3.py` (Lines 1–560)
- **What You Will Own After This Level:**
  - Explain why segmentation masks, visual attributes, and voice WER **must** have separate manifests and split units (`product_id` vs `speaker_id`).
  - Trace every one of the 9 new regression/E2E tests in `test_phase1_phase2_phase3.py`.
  - Verify how temporary directories keep tests completely isolated from real `storage/` and `.env`.

### Section 2: Plain-English Mental Model (Zero Jargon First)
Mixing synthetic shapes, attribute photos, and missing audio into one "benchmark" folder is like grading a driving test, cooking test, and spelling test with a single score — you hide what's actually unmeasured. The 3 manifests put each exam in its own sealed envelope (`segmentation`, `visual_attributes`, `voice_wer`), and `test_phase1_phase2_phase3.py` is the **automated inspector** that tries to trigger every historical bug on disposable temp folders so none can silently return.

*What breaks without it:* Synthetic shapes masquerade as real mask accuracy, speaker leakage inflates WER, and fixed bugs (gamma, shadow, fake IoU, `sandalwood`) quietly regress.

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Split Unit Hygiene:** Split visual datasets by `product_id` (so front/back shots of the same diya don't leak across tune & holdout). Split voice datasets by `speaker_id` (so memorizing one artisan's voice doesn't fake generalization).
- **`tempfile.TemporaryDirectory()` + `try/finally` restoration:** Tests swap `CONFIG.storage_root` and global dicts (`CATALOG_DB`, `JOBS_DB`, `SYSTEM2_JOBS_DB`, `durable_store`) into a temp directory and ALWAYS restore them in `finally` — zero side effects on real repo data.
- **`unittest.mock.patch`:** Used to simulate `cv2.imwrite` returning `False` cleanly without filling up the disk or corrupting file permissions.

### Section 4: Exact Inputs, Outputs & Data Shapes
- **3 Manifests:**
  - `segmentation_manifest.json`: documents `SYNTHETIC_ONLY_NO_HUMAN_MASKS`, `real_labeled_samples: []`, `split_unit: "product_id"`.
  - `visual_attributes_manifest.json`: references `eval/golden_dataset.jsonl` (43 products / 52 raw images, `golden_rendered_images_present: false`, blind holdout policy = last 20% sorted IDs per category).
  - `voice_wer_manifest.json`: `TEMPLATE_ONLY_NO_AUDIO_PRESENT`, `supported_languages: ["hi","mr","en"]`, `split_unit: "speaker_id"`.
- **Test Output:** `Ran 33 tests in 3.178s — OK` (combined with the 24 existing unit tests).

### Section 5: Exhaustive Block-by-Block Code Walkthrough
- **`test_stage_h_and_eval_metrics_honest_mask_handling`:** Verifies `ground_truth_mask=None` → `segmentation_evaluated=False`, `boundary_f1=None`, `mask_iou=None`; shape mismatch → `None` in Stage H and `ValueError` in `eval/metrics.py`; identical pair → `1.0`.
- **`test_cpu_grabcut_fallback_reports_honest_model_provenance`:** Asserts CPU fallback returns `GrabCut-Fallback` / `opencv_grabcut_v1`.
- **`test_benchmark_runner_tracks_unscored_and_failed_counts`:** Feeds 2 valid `512x512` images (missing mask + wrong shape) and 1 tiny `60x60` image → asserts `attempted=3`, `failed=1`, `scored_count=0`, `unscored_count=3`, `all_gates_passed=False`, `"GrabCut-Fallback"` recorded.
- **`test_prepare_benchmark_synthetic_silk_tassels_aligned`:** Generates synthetic suite in temp dir and confirms tassel pixels in `03_handloom_silk.jpg` (`y=755..815`) align with `03_handloom_silk_mask.png`.
- **`test_stage_f_gamma_and_stage_g_shadow_and_speckle`:** Confirms dark gray `64` brightens (`> 64.0`), `alpha=1` corner speckle at `(0,0)` does not drag bbox to origin, and contact shadow core is darker than the top-left white corner.
- **`test_stage_b_read_error_and_orchestrator_write_error`:** Verifies missing file → `READ_ERROR` and patched `cv2.imwrite=False` → `FAILED` / `WRITE_ERROR`.
- **`test_system2_hardening_seals_domain_and_word_boundaries`:** Verifies bare-string `"Silk Mark"` becomes `["Silk Mark"]`, bad domain flagged, NaN confidence clamps to `0.0`, `"Carved Sandalwood Box"` stays `ONDC:RET16` (catches alias bug!), MCQ preserves `"Handloom Mark"`, and ASCII-hyphen category syncs `domain_code`.
- **`test_system3_devanagari_weeks_and_system4_identity_and_material`:** Verifies `parse_production_days("दो सप्ताह") == 14.0`, `Brass Kalash` vs `Brass Idol` has no false identity conflict, `Silk` vs `Cotton` fires `conflict_material_family`.
- **`test_end_to_end_seller_demo_security_and_durability`:** Exercises private `/storage/*` & `/uploads/*` `403`, traversal & uncontained path `400`, inverted price band `422`, honest `LOCAL_LISTING_SAVED` / `NOT_SUBMITTED`, cross-seller `403`, exact `asset_id` approval (no empty dir on `404`), full conflict→`409`→resolve→pricing+bulk tiers→approve→idempotent `save-local` flow, and SQLite close/reopen restart durability.

### Section 6: Step-by-Step Concrete Dry-Run Trace Table
| Step | Test Method | Verified Regression | Outcome |
|---|---|---|---|
| 1 | `test_system2_hardening...` | Caught real `alias in haystack` bug where `"sandal"` matched `"sandalwood"` | Fixed in `system2/taxonomy_grounder.py:377`, now `ONDC:RET16` |
| 2 | `test_benchmark_runner...` | Missing/invalid masks + failed ingestion cannot pass gates | `attempted=3 failed=1 scored=0 all_gates_passed=False` |
| 3 | `test_end_to_end_seller_demo...` | Full photo+voice conflict → `409` → resolve → approve → idempotent SQLite save | `OK`, 1 row after restart |

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2`, `L1.6`, `L2.2`–`L2.8`, `L3.4`, `L3.9`–`L3.11`, `L4.5`, `L5.2`, `L5.5`, `L6.0a`, `L6.0b`, `L6.6b`, `L6.7`, `L6.8`.
- **Who Uses This Brick Next:** Kaggle runbook Step 1 (`docs/blueprint_execution/02_MANUAL_VERIFICATION_RUNBOOK.md`).

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why test-first caught real bugs?** Writing a regression test for every audit finding actually caught a second `"sandal"` substring bug inside `_find_best_dictionary_leaf` that the first patch missed.
- **Brutally Honest Code Audit:**
  1. All System 2/3 tests here use mocked payloads — real VLM accuracy and real ASR WER remain unmeasured until Kaggle GPU & consented audio are run.
  2. `test_end_to_end_seller_demo_security_and_durability` writes S2/S3 metadata directly rather than running live `/api/v1/system3/voice` + real image upload in the same test (covered separately in `test_system4_fusion.py`).
- **2 MNC Interview Questions & Strong Answers:**
  - *Q1: Why is `product_id` the wrong split unit for voice WER evaluation?* **A:** One speaker recording 10 products leaks their accent/mic acoustics into both train/tune and holdout, inflating apparent WER performance.
  - *Q2: Why shouldn't `all_gates_passed` be `True` when `scored_count == 0`?* **A:** Zero measured labels means zero evidence; treating an empty average (`0` or vacuously true) as a pass silently ships broken segmentation.

### Section 9: Hands-On Break-It & Rebuild-It Lab
- **Break-It Experiment:** Run `python3 -m unittest eval.test_phase1_phase2_phase3 -v` after temporarily changing `re.search(rf"\b{re.escape(alias)}\b", haystack)` back to `alias in haystack` in `system2/taxonomy_grounder.py` — watch the exact `RET12 != RET16` failure reappear!
- **Rebuild-From-Scratch Target:** Write an extra test asserting `POST /api/v1/drafts/{pid}/approve` returns `409` when `expected_version` is stale (`draft_version - 1`).

### Section 10: Mastery Check
1. Why are the 43-product / 52-image dataset and the segmentation mask benchmark tracked in separate manifests?
   <details><summary>Reveal Answer</summary>Those 43 products carry attribute labels (category, color, material), NOT ground-truth pixel masks.</details>
2. What guarantees `test_end_to_end_seller_demo_security_and_durability` never pollutes your real `storage/` folder?
   <details><summary>Reveal Answer</summary>It overrides `CONFIG.storage_root` to a `tempfile.TemporaryDirectory()` and restores every global inside a `finally:` block.</details>
3. What does `test_cpu_grabcut_fallback_reports_honest_model_provenance` prevent?
   <details><summary>Reveal Answer</summary>It prevents a CPU OpenCV fallback mask from falsely claiming to have been produced by `BiRefNet-HR`.</details>

