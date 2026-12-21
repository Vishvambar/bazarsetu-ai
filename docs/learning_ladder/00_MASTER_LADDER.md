# BazarSetu / ProjectZero V3.0 — Bottom-Up Engineering Study Guide (`docs/learning_ladder/`)

> **Purpose:** An exhaustive, textbook-grade, strictly bottom-up engineering study guide covering every module, line range, design decision, trade-off, bug/gap, and interview question across the entire `V3.0` repository.
>
> **Strict Rules Applied:**
> - **Read-only on code:** Zero modifications to any `.py`, `.sh`, `.json`, `.txt`, `.env`, or test file.
> - **Zero forward references:** Level `N` depends *only* on concepts, configs, schemas, and functions already taught in Levels `1 … N-1`.
> - **Line-accurate verification:** Every Micro-Level cites exact line numbers from the current `V3.0` source tree.
> - **10-section depth on every file:** Header & Gate → Mental Model → First-Principles Primer → Inputs/Outputs → Block-by-Block Walkthrough → Dry-Run Trace Table → Dependency Map → Decisions/Audit/Interviews → Break-It & Rebuild-It Lab → Mastery Check.

---

## 1. End-to-End Architecture Diagram (Data Flow)

```text
  Artisan Smartphone (Flutter App / BPP Client)
        │                                  │
        ▼ (JPEG / PNG / WebP)              ▼ (.wav / .m4a / .ogg / .mp3)
┌─────────────────────────────────┐  ┌─────────────────────────────────────┐
│  SYSTEM 1 — Image Intelligence  │  │   SYSTEM 3 — Voice Intelligence     │
│  (GPU 0: cuda:0, FP16)          │  │   (CPU/Network + opt. GPU 1 LLM)    │
│  Stage A: Ingestion & SHA-256   │  │   1. Immutable audio archival       │
│  Stage B: Quality Gate (QA)     │  │   2. Pre-ASR gate (magic/PCM/probe) │
│  Stage C/D: BiRefNet-HR Matting │  │   3. Groq Whisper v3 Turbo ASR      │
│  Stage D*: SAM 2 Tap Fallback   │  │   4. Post-ASR no-speech gate        │
│  Stage F: Deterministic Polish  │  │   5. Rule-based / Gemma 4 extractor │
│  Stage G: 1200x1200 + Shadow    │  │   6. EN/HI/MR unit/price normalizer │
│  Stage H: ΔE00 / F1 / IoU Gate  │  │   -> metadata/system3_voice.json    │
│  Stage E: Immutable Product     │  └──────────────────┬──────────────────┘
│           Master Asset Bundle   │                     │
└───────────────┬─────────────────┘                     │
                │ (Stage G Studio Image                 │
                │  + original/ for label crop)          │
                ▼                                       │
┌──────────────────────────────────────────┐            │
│  SYSTEM 2 — Visual Catalog Intelligence  │            │
│  (GPU 1: Gemma 4 12B QAT via llama.cpp   │            │
│   + GPU 0: SigLIP-base-patch16-384 FP16) │            │
│  • Compact single-line wire JSON prompt  │            │
│  • High-res label escalation (no OCR)    │            │
│  • 2-Stage ONDC Taxonomy Grounding       │            │
│  • 768-d Visual Duplicate Search Index   │            │
│  • Product-specific 2–5 Seller MCQs      │            │
│  -> metadata/system2_intelligence.json   │            │
└──────────────────┬───────────────────────┘            │
                   │                                    │
                   └─────────────────┬──────────────────┘
                                     ▼
                ┌──────────────────────────────────────────┐
                │   SYSTEM 4 — Multimodal Fusion & Audit   │
                │   (Pure Python, Deterministic, Zero LLM) │
                │   • Merges S2 + S3 with field provenance │
                │   • Detects 4 cross-modal conflict types │
                │   • Generates targeted clarification MCQ │
                │   • Seller resolution -> human_confirmed │
                │   -> metadata/system4_multimodal.json    │
                └────────────────────┬─────────────────────┘
                                     ▼
                ┌──────────────────────────────────────────┐
                │  API Shell (FastAPI + ThreadPool + Lock) │
                │  storage/active_listings.json            │
                │  Cloudflare / ngrok Tunnel (Kaggle T4x2) │
                └──────────────────────────────────────────┘
```

---

## 2. Internal Module Dependency Graph (Topological Order)

```text
TIER 1 — Foundations (0 internal imports)
  requirements.txt + .env contract + .gitignore
  config.py  (CONFIG, dataclasses, Kaggle/local switch)
  core/device.py  (DEVICE_MGR, CUDA streams, Turing FP16)
  core/product_master.py  (Part A: path security, records | Part B: ProductMasterManager)
          │
          ├──► TIER 2 — System 1: Product Image Intelligence
          │      stage_a_ingestion.py  ──(core.product_master)
          │      stage_b_quality.py    ──(config)
          │      stage_cd_segmentation.py ──(config, core.device)
          │      stage_d_sam2.py       ──(config, core.device)
          │      stage_f_polish.py     ──(config)
          │      stage_g_rendering.py  ──(config)
          │      stage_h_fidelity.py   ──(config)
          │      orchestrator.py       ──(config, core.*, all stage_*.py)
          │
          ├──► TIER 3 — System 2: Visual Catalog Intelligence
          │      system2/schemas.py         (0 internal imports)
          │      system2/siglip_encoder.py  (0 internal imports)
          │      system2/engine.py          ──(system2.schemas)         [Parts A/B/C]
          │      system2/visual_search.py   ──(config, core.product_master,
          │                                    system2.{schemas,siglip_encoder,engine}) [Parts A/B]
          │      system2/taxonomy_grounder.py ──(system2.{schemas,siglip_encoder}) [Parts A/B]
          │      system2/question_generator.py ──(system2.{schemas,taxonomy_grounder}) [Parts A/B]
          │
          ├──► TIER 4 — System 3: Voice Intelligence
          │      system3/schemas.py         (0 internal imports)
          │      system3/audio_quality.py   ──(system3.schemas)         [Parts A/B]
          │      system3/asr_provider.py    (0 internal imports)
          │      system3/unit_normalizer.py ──(system3.schemas)
          │      system3/extractor.py       ──(system3.schemas)         [Parts A/B]
          │      system3/engine.py          ──(config, core.product_master, all system3.*)
          │
          └──► TIER 5 — System 4: Multimodal Fusion & Resolution
                 system4/schemas.py               ──(system2.schemas)
                 system4/contradiction_detector.py ──(system2.schemas, system3.schemas,
                                                      system3.unit_normalizer, system4.schemas) [Parts A/B]
                 system4/fuser.py                 ──(config, core.product_master, s2/s3/s4)
                 system4/resolver.py              ──(config, core.product_master, s4.contradiction_detector, s4.schemas)
                         │
                         ▼
          TIER 6 — API Shell, Evals, Tests & Kaggle Deployment
                 api/schemas.py  ──(system2.schemas, system3.schemas, system4.schemas)
                 api/server.py   ──(config, core.*, pipeline.*, system2.*, system3.*, system4.*, api.schemas) [Parts A–E]
                 eval/metrics.py, prepare_benchmark.py, benchmark_runner.py
                 eval/prepare_system2_golden.py, system2_eval.py, kaggle runners
                 eval/test_*.py (security, API, System 2, System 3, System 4)
                 kaggle/setup_kaggle.sh, run_kaggle.py, start_api_tunnel.py
```

> **Note on Exact Topological Placement:**
> 1. `api/schemas.py` imports `system2.schemas`, `system3.schemas`, and `system4.schemas`. To strictly enforce **zero forward references**, it is taught at the start of Tier 6 (`L6.1`), immediately before `api/server.py`.
> 2. `system2/visual_search.py` imports `PATCH_SIZE`, `System2Engine`, and `compute_patch_aligned_size` from `system2/engine.py`. Therefore `system2/engine.py` (`L3.3–L3.5`) is taught *before* `system2/visual_search.py` (`L3.6–L3.7`).
> 3. Thin package re-export files (`core/__init__.py`, `pipeline/__init__.py`, `system2/__init__.py`, `system3/__init__.py`, `system4/__init__.py`, `api/__init__.py`) contain only `__all__` imports/exports and are noted in each tier's dependency maps.

---

## 3. Master Progress Tracker & Ordered Study Checklist

### Tier 1 — Foundations (`tier_01_foundations/`)

| Done | Level ID | File Link | Source Code Covered (Line Range) | Prerequisites | Est. Time |
| :---: | :--- | :--- | :--- | :--- | :---: |
| [x] | `L1.1` | [L_1_1_env_and_dependencies.md](tier_01_foundations/L_1_1_env_and_dependencies.md) | `requirements.txt` (1–16), `.gitignore` (1–27), `.env` contract (env refs in code) | None — Starting Point | 20 min |
| [x] | `L1.2` | [L_1_2_config.md](tier_01_foundations/L_1_2_config.md) | `config.py` (1–105) | `L1.1` | 25 min |
| [x] | `L1.3` | [L_1_3_core_device.md](tier_01_foundations/L_1_3_core_device.md) | `core/device.py` (1–86) | `L1.1` | 25 min |
| [x] | `L1.4` | [L_1_4_product_master_part_a_security.md](tier_01_foundations/L_1_4_product_master_part_a_security.md) | `core/product_master.py` Part A (1–85) | `L1.1` | 30 min |
| [x] | `L1.5` | [L_1_5_product_master_part_b_manager.md](tier_01_foundations/L_1_5_product_master_part_b_manager.md) | `core/product_master.py` Part B (86–203) | `L1.4` | 30 min |

### Tier 2 — System 1: Product Image Intelligence (`tier_02_system1_vision/`)

| Done | Level ID | File Link | Source Code Covered (Line Range) | Prerequisites | Est. Time |
| :---: | :--- | :--- | :--- | :--- | :---: |
| [x] | `L2.1` | [L_2_1_stage_a_ingestion.md](tier_02_system1_vision/L_2_1_stage_a_ingestion.md) | `pipeline/stage_a_ingestion.py` (1–99) | `L1.4`, `L1.5` | 25 min |
| [x] | `L2.2` | [L_2_2_stage_b_quality.md](tier_02_system1_vision/L_2_2_stage_b_quality.md) | `pipeline/stage_b_quality.py` (1–127) | `L1.2` | 35 min |
| [x] | `L2.3` | [L_2_3_stage_cd_segmentation.md](tier_02_system1_vision/L_2_3_stage_cd_segmentation.md) | `pipeline/stage_cd_segmentation.py` (1–236) | `L1.2`, `L1.3` | 45 min |
| [x] | `L2.4` | [L_2_4_stage_d_sam2.md](tier_02_system1_vision/L_2_4_stage_d_sam2.md) | `pipeline/stage_d_sam2.py` (1–109) | `L1.2`, `L1.3` | 30 min |
| [x] | `L2.5` | [L_2_5_stage_f_polish.md](tier_02_system1_vision/L_2_5_stage_f_polish.md) | `pipeline/stage_f_polish.py` (1–170) | `L1.2` | 40 min |
| [x] | `L2.6` | [L_2_6_stage_g_rendering.md](tier_02_system1_vision/L_2_6_stage_g_rendering.md) | `pipeline/stage_g_rendering.py` (1–143) | `L1.2` | 35 min |
| [x] | `L2.7` | [L_2_7_stage_h_fidelity.md](tier_02_system1_vision/L_2_7_stage_h_fidelity.md) | `pipeline/stage_h_fidelity.py` (1–132) | `L1.2` | 35 min |
| [x] | `L2.8` | [L_2_8_orchestrator.md](tier_02_system1_vision/L_2_8_orchestrator.md) | `pipeline/orchestrator.py` (1–260) | `L1.2`–`L1.5`, `L2.1`–`L2.7` | 45 min |

### Tier 3 — System 2: Visual Catalog Intelligence (`tier_03_system2_intelligence/`)

| Done | Level ID | File Link | Source Code Covered (Line Range) | Prerequisites | Est. Time |
| :---: | :--- | :--- | :--- | :--- | :---: |
| [x] | `L3.1` | [L_3_1_system2_schemas.md](tier_03_system2_intelligence/L_3_1_system2_schemas.md) | `system2/schemas.py` (1–220) | `L1.1` | 35 min |
| [x] | `L3.2` | [L_3_2_siglip_encoder.md](tier_03_system2_intelligence/L_3_2_siglip_encoder.md) | `system2/siglip_encoder.py` (1–162) | `L1.1`, `L1.3` | 35 min |
| [x] | `L3.3` | [L_3_3_system2_engine_part_a_prompt_and_config.md](tier_03_system2_intelligence/L_3_3_system2_engine_part_a_prompt_and_config.md) | `system2/engine.py` Part A (1–175) | `L3.1` | 40 min |
| [x] | `L3.4` | [L_3_4_system2_engine_part_b_coercion_and_wire.md](tier_03_system2_intelligence/L_3_4_system2_engine_part_b_coercion_and_wire.md) | `system2/engine.py` Part B (176–469) | `L3.3` | 45 min |
| [x] | `L3.5` | [L_3_5_system2_engine_part_c_runtime_and_predict.md](tier_03_system2_intelligence/L_3_5_system2_engine_part_c_runtime_and_predict.md) | `system2/engine.py` Part C (470–706) | `L3.3`, `L3.4` | 50 min |
| [x] | `L3.6` | [L_3_6_visual_search_part_a_index.md](tier_03_system2_intelligence/L_3_6_visual_search_part_a_index.md) | `system2/visual_search.py` Part A (1–179) | `L1.2`, `L1.4`, `L3.1`, `L3.2`, `L3.3` | 35 min |
| [x] | `L3.7` | [L_3_7_visual_search_part_b_escalation.md](tier_03_system2_intelligence/L_3_7_visual_search_part_b_escalation.md) | `system2/visual_search.py` Part B (180–321) | `L3.5`, `L3.6` | 35 min |
| [x] | `L3.8` | [L_3_8_taxonomy_grounder_part_a_catalog.md](tier_03_system2_intelligence/L_3_8_taxonomy_grounder_part_a_catalog.md) | `system2/taxonomy_grounder.py` Part A (1–281) | `L3.1`, `L3.2` | 35 min |
| [x] | `L3.9` | [L_3_9_taxonomy_grounder_part_b_grounding.md](tier_03_system2_intelligence/L_3_9_taxonomy_grounder_part_b_grounding.md) | `system2/taxonomy_grounder.py` Part B (282–485) | `L3.8` | 40 min |
| [x] | `L3.10` | [L_3_10_question_generator_part_a_verify.md](tier_03_system2_intelligence/L_3_10_question_generator_part_a_verify.md) | `system2/question_generator.py` Part A (1–244) | `L3.1`, `L3.9` | 35 min |
| [x] | `L3.11` | [L_3_11_question_generator_part_b_catalog_and_apply.md](tier_03_system2_intelligence/L_3_11_question_generator_part_b_catalog_and_apply.md) | `system2/question_generator.py` Part B (245–532) | `L3.10` | 40 min |

### Tier 4 — System 3: Voice Intelligence (`tier_04_system3_voice/`)

| Done | Level ID | File Link | Source Code Covered (Line Range) | Prerequisites | Est. Time |
| :---: | :--- | :--- | :--- | :--- | :---: |
| [x] | `L4.1` | [L_4_1_system3_schemas.md](tier_04_system3_voice/L_4_1_system3_schemas.md) | `system3/schemas.py` (1–69) | `L1.1` | 20 min |
| [x] | `L4.2` | [L_4_2_audio_quality_part_a_pre_asr.md](tier_04_system3_voice/L_4_2_audio_quality_part_a_pre_asr.md) | `system3/audio_quality.py` Part A (1–162) | `L4.1` | 35 min |
| [x] | `L4.3` | [L_4_3_audio_quality_part_b_ffprobe_and_post_asr.md](tier_04_system3_voice/L_4_3_audio_quality_part_b_ffprobe_and_post_asr.md) | `system3/audio_quality.py` Part B (163–320) | `L4.2` | 35 min |
| [x] | `L4.4` | [L_4_4_asr_provider.md](tier_04_system3_voice/L_4_4_asr_provider.md) | `system3/asr_provider.py` (1–194) | `L1.1` | 35 min |
| [x] | `L4.5` | [L_4_5_unit_normalizer.md](tier_04_system3_voice/L_4_5_unit_normalizer.md) | `system3/unit_normalizer.py` (1–200) | `L4.1` | 35 min |
| [x] | `L4.6` | [L_4_6_extractor_part_a_dictionaries_and_rules.md](tier_04_system3_voice/L_4_6_extractor_part_a_dictionaries_and_rules.md) | `system3/extractor.py` Part A (1–205) | `L4.1` | 30 min |
| [x] | `L4.7` | [L_4_7_extractor_part_b_gemma4.md](tier_04_system3_voice/L_4_7_extractor_part_b_gemma4.md) | `system3/extractor.py` Part B (206–282) | `L3.5`, `L4.6` | 25 min |
| [x] | `L4.8` | [L_4_8_system3_engine.md](tier_04_system3_voice/L_4_8_system3_engine.md) | `system3/engine.py` (1–210) | `L1.2`, `L1.5`, `L4.1`–`L4.7` | 40 min |

### Tier 5 — System 4: Multimodal Fusion & Resolution (`tier_05_system4_fusion/`)

| Done | Level ID | File Link | Source Code Covered (Line Range) | Prerequisites | Est. Time |
| :---: | :--- | :--- | :--- | :--- | :---: |
| [x] | `L5.1` | [L_5_1_system4_schemas.md](tier_05_system4_fusion/L_5_1_system4_schemas.md) | `system4/schemas.py` (1–76) | `L3.1` | 20 min |
| [x] | `L5.2` | [L_5_2_contradiction_detector_part_a_checks.md](tier_05_system4_fusion/L_5_2_contradiction_detector_part_a_checks.md) | `system4/contradiction_detector.py` Part A (1–205) | `L3.1`, `L4.1`, `L4.5`, `L5.1` | 40 min |
| [x] | `L5.3` | [L_5_3_contradiction_detector_part_b_mcqs.md](tier_05_system4_fusion/L_5_3_contradiction_detector_part_b_mcqs.md) | `system4/contradiction_detector.py` Part B (206–303) | `L5.2` | 25 min |
| [x] | `L5.4` | [L_5_4_fuser.md](tier_05_system4_fusion/L_5_4_fuser.md) | `system4/fuser.py` (1–260) | `L1.2`, `L1.4`, `L3.1`, `L4.1`, `L5.1`–`L5.3` | 45 min |
| [x] | `L5.5` | [L_5_5_resolver.md](tier_05_system4_fusion/L_5_5_resolver.md) | `system4/resolver.py` (1–109) | `L1.2`, `L1.4`, `L5.1`, `L5.3` | 25 min |

### Tier 6 — API Shell, Evals, Tests & Kaggle Deployment (`tier_06_api_evals_infra/`)

| Done | Level ID | File Link | Source Code Covered (Line Range) | Prerequisites | Est. Time |
| :---: | :--- | :--- | :--- | :--- | :---: |
| [x] | `L6.1` | [L_6_1_api_schemas.md](tier_06_api_evals_infra/L_6_1_api_schemas.md) | `api/schemas.py` (1–252) | `L3.1`, `L4.1`, `L5.1` | 30 min |
| [x] | `L6.2` | [L_6_2_api_server_part_a_init_and_locks.md](tier_06_api_evals_infra/L_6_2_api_server_part_a_init_and_locks.md) | `api/server.py` Part A (1–290) | `L1`–`L5`, `L6.1` | 45 min |
| [x] | `L6.3` | [L_6_3_api_server_part_b_system1_routes.md](tier_06_api_evals_infra/L_6_3_api_server_part_b_system1_routes.md) | `api/server.py` Part B (291–665) | `L6.2` | 45 min |
| [x] | `L6.4` | [L_6_4_api_server_part_c_bpp_bridge.md](tier_06_api_evals_infra/L_6_4_api_server_part_c_bpp_bridge.md) | `api/server.py` Part C (666–888) | `L6.2`, `L6.3` | 40 min |
| [x] | `L6.5` | [L_6_5_api_server_part_d_system2_routes.md](tier_06_api_evals_infra/L_6_5_api_server_part_d_system2_routes.md) | `api/server.py` Part D (889–1289) | `L6.2`–`L6.4` | 50 min |
| [x] | `L6.6` | [L_6_6_api_server_part_e_system3_4_routes.md](tier_06_api_evals_infra/L_6_6_api_server_part_e_system3_4_routes.md) | `api/server.py` Part E (1290–1449) | `L6.2`–`L6.5` | 35 min |
| [x] | `L6.7` | [L_6_7_eval_metrics.md](tier_06_api_evals_infra/L_6_7_eval_metrics.md) | `eval/metrics.py` (1–72) | `L2.7` | 25 min |
| [x] | `L6.8` | [L_6_8_eval_prepare_and_benchmark.md](tier_06_api_evals_infra/L_6_8_eval_prepare_and_benchmark.md) | `eval/prepare_benchmark.py` (1–129), `eval/benchmark_runner.py` (1–138) | `L2.8`, `L6.7` | 35 min |
| [x] | `L6.9` | [L_6_9_eval_prepare_system2_golden.md](tier_06_api_evals_infra/L_6_9_eval_prepare_system2_golden.md) | `eval/prepare_system2_golden.py` (1–188) | `L2.8` | 30 min |
| [x] | `L6.10` | [L_6_10_eval_system2_eval.md](tier_06_api_evals_infra/L_6_10_eval_system2_eval.md) | `eval/system2_eval.py` (1–271) | `L3.1` | 40 min |
| [x] | `L6.11` | [L_6_11_eval_system2_kaggle_runners.md](tier_06_api_evals_infra/L_6_11_eval_system2_kaggle_runners.md) | `eval/profile_system2_kaggle.py` (1–115), `eval/run_system2_kaggle_eval.py` (1–121), `eval/verify_system2_kaggle_fullstack.py` (1–146) | `L3.5`, `L6.5`, `L6.9`, `L6.10` | 40 min |
| [x] | `L6.12` | [L_6_12_tests_security_and_api.md](tier_06_api_evals_infra/L_6_12_tests_security_and_api.md) | `eval/test_product_master_security.py` (1–81), `eval/test_api_endpoints.py` (1–170) | `L1.4`, `L6.3`, `L6.4` | 30 min |
| [x] | `L6.13` | [L_6_13_tests_system2_suite.md](tier_06_api_evals_infra/L_6_13_tests_system2_suite.md) | `eval/test_system2_engine.py` (1–256), `eval/test_system2_eval.py` (1–201), `eval/test_system2_steps5_6.py` (1–289), `eval/test_system2_api_concurrency.py` (1–242) | `L3.1`–`L3.11`, `L6.5`, `L6.10` | 45 min |
| [x] | `L6.14` | [L_6_14_tests_system3_and_system4.md](tier_06_api_evals_infra/L_6_14_tests_system3_and_system4.md) | `eval/test_system3_voice.py` (1–193), `eval/test_system4_fusion.py` (1–274) | `L4.8`, `L5.5`, `L6.6` | 35 min |
| [x] | `L6.15` | [L_6_15_kaggle_setup_and_runner.md](tier_06_api_evals_infra/L_6_15_kaggle_setup_and_runner.md) | `kaggle/setup_kaggle.sh` (1–117), `kaggle/run_kaggle.py` (1–90) | `L1.1`, `L2.8`, `L3.5` | 35 min |
| [x] | `L6.16` | [L_6_16_kaggle_api_tunnel.md](tier_06_api_evals_infra/L_6_16_kaggle_api_tunnel.md) | `kaggle/start_api_tunnel.py` (1–162) | `L6.2`–`L6.6` | 25 min |
