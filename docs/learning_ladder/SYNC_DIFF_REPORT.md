# `docs/learning_ladder/` Forensic Sync & Drift Report

**Audit Baseline Commit:** `443adc5` (`docs: add bottom-up V3.0 engineering learning ladder (54 guides)`)
**Current Target Branch:** `feat/blueprint-v1-phases-1-3` (`HEAD` + local working tree docs only; **zero code edits by this sync**)
**Guardrail Check:** Read-only on all `.py`, `.sh`, `.json`, `.txt`, `.env`, and test files.

---

## 1. Detected Code Changes Summary

Since `443adc5`, **21 existing source/eval files were modified** and **6 new code/manifest files were added** (`core/store.py`, `system5/catalogue_builder.py`, `system6/pricing.py`, `eval/manifests/*.json`, `eval/test_phase1_phase2_phase3.py`). Root documentation specs were moved to `docs/specs/` and `V3_kaggle_bundle.zip` to `archive/` (no code imports changed).

**28 source/config/test/infra files are 100% unchanged** and are **NOT rewritten** (diff-driven quota discipline).

---

## 2. File-by-File Sync Matrix

| Source File | Lines (Old → New) | Existing Level(s) | Status | Exact Diff Summary & Line Shifts |
|---|---:|---|---|---|
| `requirements.txt` | 16 → 16 | `L1.1` | `UNCHANGED` | No diff |
| `.gitignore` | 27 → 27 | `L1.1` | `UNCHANGED` | No diff |
| `config.py` | 105 → 105 | `L1.2` | `UNCHANGED` | No diff |
| `core/device.py` | 86 → 86 | `L1.3` | `UNCHANGED` | No diff |
| `core/product_master.py` | 203 → 209 | `L1.4`, `L1.5` | `UPDATE_IN_PLACE` | `safe_path_segment` rejects `len>128` & leading `.`; `FidelityMetricsRecord` `Optional[float]` + `segmentation_evaluated`/`metric_note`/`record_schema_version`; atomic `save_metadata` (+6 lines) |
| `core/store.py` | — → 272 | `L1.6` | `NEW_LEVEL` | New SQLite WAL durable store (5 tables, idempotent upserts, observability events) |
| `pipeline/stage_a_ingestion.py` | 99 → 109 | `L2.1` | `UPDATE_IN_PLACE` | Sorted `ALLOWED_EXTENSIONS`; dynamic size message; catches `ValueError` from `store_original` (+10 lines) |
| `pipeline/stage_b_quality.py` | 127 → 128 | `L2.2` | `UPDATE_IN_PLACE` | Uses `self.cfg.min_edge_margin_px`; `evaluate_file` returns `READ_ERROR` (+1 line) |
| `pipeline/stage_cd_segmentation.py` | 236 → 250 | `L2.3` | `UPDATE_IN_PLACE` | Fixed `cand.is_dir() and (...)` precedence; honest `GrabCut-Fallback` provenance; border-aware Otsu polarity + degenerate bbox guard (+14 lines) |
| `pipeline/stage_d_sam2.py` | 109 → 109 | `L2.4` | `UNCHANGED` | No diff |
| `pipeline/stage_f_polish.py` | 170 → 172 | `L2.5` | `UPDATE_IN_PLACE` | **Bug fixed:** `** gamma` (was `1/gamma`); LAB `L` rescaled by `100/255` (+2 lines) |
| `pipeline/stage_g_rendering.py` | 143 → 148 | `L2.6` | `UPDATE_IN_PLACE` | **Bugs fixed:** separate core/diffuse shadow blurs; `alpha > 16` crop threshold; `INTER_CUBIC` upscale (+5 lines) |
| `pipeline/stage_h_fidelity.py` | 132 → 169 | `L2.7` | `UPDATE_IN_PLACE` | **Bug fixed:** removed hardcoded `0.95`/`0.96`; `MORPH_ELLIPSE`; `None` when mask missing/mismatched; safe BGR→RGB + 50k subsample + LAB `L` rescale (+37 lines) |
| `pipeline/orchestrator.py` | 260 → 302 | `L2.8` | `UPDATE_IN_PLACE` | Default `unknown` model; `cv2.imwrite` return checks (`WRITE_ERROR`); propagates `mask_iou`/`segmentation_evaluated`/`metric_note`; ordered `process_batch` (+42 lines) |
| `system2/schemas.py` | 220 → 220 | `L3.1` | `UNCHANGED` | No diff |
| `system2/siglip_encoder.py` | 162 → 162 | `L3.2` | `UNCHANGED` | No diff |
| `system2/engine.py` | 706 → 746 | `L3.3`, `L3.4`, `L3.5` | `UPDATE_IN_PLACE` | `_coerce_domain_checked`, NaN/pessimistic `_clamp_conf` default `0.0`, bare-string `seals`/`snippets` guard, JSON `dict` check (+40 lines in Part B/C) |
| `system2/visual_search.py` | 321 → 321 | `L3.6`, `L3.7` | `UNCHANGED` | No diff |
| `system2/taxonomy_grounder.py` | 485 → 492 | `L3.8`, `L3.9` | `UPDATE_IN_PLACE` | **Bugs fixed:** word-boundary regex on keyword rules AND dictionary aliases (`sandalwood` ≠ `sandal`); re-select leaf in `resolved_domain` (+7 lines) |
| `system2/question_generator.py` | 532 → 545 | `L3.10`, `L3.11` | `UPDATE_IN_PLACE` | Word-boundary `sandal` fix; preserves detected seals; `verify_category` handles `"—"`/`" - "` & syncs `domain_code` (+13 lines) |
| `system3/schemas.py` | 69 → 69 | `L4.1` | `UNCHANGED` | No diff |
| `system3/audio_quality.py` | 320 → 320 | `L4.2`, `L4.3` | `UNCHANGED` | No diff |
| `system3/asr_provider.py` | 194 → 194 | `L4.4` | `UNCHANGED` | No diff |
| `system3/unit_normalizer.py` | 200 → 200 | `L4.5` | `UPDATE_IN_PLACE` | **Bug fixed:** Devanagari weeks (`दो सप्ताह == 14.0`); Indic lookahead boundary |
| `system3/extractor.py` | 282 → 282 | `L4.6`, `L4.7` | `UNCHANGED` | No diff |
| `system3/engine.py` | 210 → 210 | `L4.8` | `UNCHANGED` | No diff |
| `system4/schemas.py` | 76 → 76 | `L5.1` | `UNCHANGED` | No diff |
| `system4/contradiction_detector.py` | 303 → 333 | `L5.2`, `L5.3` | `UPDATE_IN_PLACE` | **Bug fixed:** multi-group `_infer_identity_groups` (`Brass Kalash` vs `Brass Idol`); high-stakes sub-material conflicts; `quantity_weight` defaults `use_vision` (+30 lines) |
| `system4/fuser.py` | 260 → 267 | `L5.4` | `UPDATE_IN_PLACE` | Snapshot-checked auto-resolve; atomic `.tmp` + `replace()` (+7 lines) |
| `system4/resolver.py` | 109 → 128 | `L5.5` | `UPDATE_IN_PLACE` | `_ALLOWED_TARGET_FIELDS` allowlist; atomic `.tmp` + `replace()` (+19 lines) |
| `system6/pricing.py` | — → 109 | `L6.0a` | `NEW_LEVEL` | Pure arithmetic cost/floor/gross-margin/bulk-tier/price-band module |
| `system5/catalogue_builder.py` | — → 321 | `L6.0b` | `REWRITE_OR_SPLIT` | 321 lines — ensure full 10-section deep walkthrough (exact quotes, Branch Matrix, Dual Traces) |
| `api/schemas.py` | 252 → 306 | `L6.1` | `UPDATE_IN_PLACE` | Optional `FidelityInfo`; `SellerApprovalRequest.asset_id`; price-band `@model_validator`; honest `LOCAL_LISTING_SAVED`/`NOT_SUBMITTED`; Draft/Pricing/Obs schemas (+54 lines) |
| `api/server.py` | 1449 → 2074 | `L6.2`–`L6.6`, `L6.6b` | `UPDATE_IN_PLACE` + `NEW_LEVEL` | Security helpers, private `/storage/*`, upload caps, seller scoping, honest publish, `run_in_executor`, `DurableStore`, `WeakKeyDictionary`, drafts/pricing/obs (+625 lines) |
| `eval/metrics.py` | 72 → 75 | `L6.7` | `UPDATE_IN_PLACE` | Shape-mismatch `ValueError`; `MORPH_ELLIPSE` (+3 lines) |
| `eval/prepare_benchmark.py` | 129 → 131 | `L6.8` | `UPDATE_IN_PLACE` | Seeded `rng = default_rng(42)`; shared tassel `dx` (+2 lines) |
| `eval/benchmark_runner.py` | 138 → 197 | `L6.8` | `UPDATE_IN_PLACE` | Removed `ious.append(0.96)`; honest coverage/failures/`models_used`/`unscored_reasons`; `--report_out` (+59 lines) |
| `eval/prepare_system2_golden.py` | 188 → 188 | `L6.9` | `UNCHANGED` | No diff |
| `eval/system2_eval.py` | 271 → 293 | `L6.10` | `UPDATE_IN_PLACE` | Zero-denominator `None` + `label_coverage` (+22 lines) |
| `eval/profile_system2_kaggle.py` | 115 → 115 | `L6.11` | `UNCHANGED` | No diff |
| `eval/run_system2_kaggle_eval.py` | 121 → 121 | `L6.11` | `UNCHANGED` | No diff |
| `eval/verify_system2_kaggle_fullstack.py` | 146 → 146 | `L6.11` | `UNCHANGED` | No diff |
| `eval/test_product_master_security.py` | 81 → 81 | `L6.12` | `UNCHANGED` | No diff |
| `eval/test_api_endpoints.py` | 170 → 170 | `L6.12` | `UNCHANGED` | No diff |
| `eval/test_system2_engine.py` | 256 → 256 | `L6.13` | `UNCHANGED` | No diff |
| `eval/test_system2_eval.py` | 201 → 201 | `L6.13` | `UNCHANGED` | No diff |
| `eval/test_system2_steps5_6.py` | 289 → 289 | `L6.13` | `UNCHANGED` | No diff |
| `eval/test_system2_api_concurrency.py` | 242 → 242 | `L6.13` | `UNCHANGED` | No diff |
| `eval/test_system3_voice.py` | 193 → 193 | `L6.14` | `UNCHANGED` | No diff |
| `eval/test_system4_fusion.py` | 274 → 274 | `L6.14` | `UNCHANGED` | No diff |
| `eval/manifests/*.json` + `eval/test_phase1_phase2_phase3.py` | — → 622 | `L6.14b` | `NEW_LEVEL` | Separate S1/S2/S3 manifests + 9 regression & E2E tests |
| `kaggle/setup_kaggle.sh` | 117 → 117 | `L6.15` | `UNCHANGED` | No diff |
| `kaggle/run_kaggle.py` | 90 → 90 | `L6.15` | `UNCHANGED` | No diff |
| `kaggle/start_api_tunnel.py` | 162 → 162 | `L6.16` | `UNCHANGED` | No diff |

---

## 3. Topological Order Check

- `core/store.py` (`L1.6`) has **zero internal imports** → cleanly placed at the end of Tier 1.
- `system6/pricing.py` (`L6.0a`) has **zero internal imports** → cleanly placed before `system5/catalogue_builder.py` (`L6.0b`).
- `system5/catalogue_builder.py` (`L6.0b`) imports `config`, `core.product_master`, `system4.schemas`, `system6.pricing` → strictly before `api/schemas.py` (`L6.1`).
- `api/schemas.py` (`L6.1`) imports `s2/s3/s4/s5/s6` → strictly before `api/server.py` (`L6.2`–`L6.6b`).
- **Zero forward references.** No renumbering of existing `L1.1`–`L6.16` IDs is required.

---

## 4. Ordered Sync Checklist

- [x] **Batch 1 — Tier 1 & Tier 2 (`L1.4`, `L1.5`, `L1.6`, `L2.1`–`L2.3`, `L2.5`–`L2.8`):** Read exact live code blocks, update Section 1/5/6/8 (add Branch & Exception Matrix + Dual Dry-Run Traces + mark fixed bugs resolved).
- [x] **Batch 2 — Tier 3, 4 & 5 (`L3.4`, `L3.9`, `L3.10`, `L3.11`, `L4.5`, `L5.2`, `L5.3`, `L5.4`, `L5.5`):** Exact line numbers, resolved bugs (`sandalwood`, `दो सप्ताह`, `Brass Kalash`), Branch & Exception Matrix.
- [x] **Batch 3 — Tier 6 (`L6.0a`, `L6.0b`, `L6.1`–`L6.6`, `L6.6b`, `L6.7`, `L6.8`, `L6.10`, `L6.14b`):** Exact shifted line ranges for `api/server.py` (2074 lines), full 10-section upgrades with Branch Matrix + Dual Traces.
- [x] **Batch 4 — Master Ladder Sync & Programmatic Verification:** Update `00_MASTER_LADDER.md` with exact live line ranges, run 6-invariant verification script, confirm `git status -s` shows ONLY `docs/learning_ladder/` touched by this sync pass.
