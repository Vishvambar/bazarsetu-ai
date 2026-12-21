# BaazarSetu V3.0 — Implementation & Verification Status Matrix

**Baseline Commit:** `443adc594afcda9130abbf4ae20bca93014a8dfd` (`main`, uncommitted local patches — not pushed)
**Environment Verified:** Python `3.14.10`, `torch 2.12.1+cu130` (`cuda=False`), `cv2 5.0.0`, `fastapi 0.136.3`, `pydantic 2.12.5`, `httpx 0.28.1`
**Offline Test Suite:** `33/33` passing (`3.178s`) via `python3 -m unittest eval.test_product_master_security eval.test_system2_engine eval.test_system2_eval eval.test_system2_steps5_6 eval.test_system2_api_concurrency eval.test_system3_voice eval.test_system4_fusion eval.test_phase1_phase2_phase3`

> **Honesty Note:** Local host has **no CUDA GPU** and is missing `transformers`, `skimage`, `llama_cpp`, and `sam2`. All neural model runs (BiRefNet, SAM 2, Gemma 4, SigLIP) and live ASR calls (Groq Whisper) are **not run / blocked** locally and are never reported as real model accuracy.

---

## Phase Checklist (Phases 1–4)

- [x] **Phase 1.1 — Metrics & Model Provenance (`offline-verified`):** Removed fabricated `0.95`/`0.96`/`0.98` IoU/F1 stubs across Stage H, `orchestrator.py`, `api/server.py`, and `benchmark_runner.py`. Missing/unreadable/incompatible masks report `"not evaluated"` with reason; `all_gates_passed` requires `attempted > 0 and failed == 0 and scored_count > 0`. CPU fallback honestly reports `GrabCut-Fallback` / `opencv_grabcut_v1`. Fixed synthetic silk tassel alignment with shared RNG offset.
- [x] **Phase 1.2 — Image & Job Correctness (`offline-verified`):** Fixed Stage F gamma inversion (`** gamma`), Stage G shadow overwrite (separate core & diffuse blurs), Stage G `alpha=1` speckle crop (`alpha > 16`), Stage B `READ_ERROR`, `orchestrator.py` `cv2.imwrite` failure detection (`WRITE_ERROR`), exact `asset_id` approval (no empty dir creation on 404), and non-blocking `run_in_executor` offloading in async studio upload routes.
- [x] **Phase 1.3 — Honest Status & Private Defaults (`offline-verified`):** Replaced `"PUBLISHED_ON_ONDC"` / `"active and ready on ONDC rails"` with `LOCAL_LISTING_SAVED` + `external_marketplace_status="NOT_SUBMITTED"`. Restricted CORS, blocked private `/storage/*` paths (`active_listings.json`, `bazarsetu.db`, `original/`, `audio/`, `metadata/`) and `/uploads/*`, enforced streaming upload limits (`413`), validated path containment (`400`), added `X-Seller-Id` scoping (`403`) and optional `BAZARSETU_API_KEY` (`401`), and added price-band validation (`422`).
- [x] **Phase 2.4 — Visual Attributes (`offline-verified` with mocks; GPU `blocked`):** Hardened `system2/engine.py` (bare-string seals, NaN/pessimistic confidence default `0.0`, fallback review flags), `system2/taxonomy_grounder.py` (word-boundary regex on both keyword rules AND dictionary aliases so `"sandalwood"` never matches `"sandal"`), and `system2/question_generator.py` (preserves detected seals, ASCII hyphen + `domain_code` sync).
- [x] **Phase 2.5 — Optional Voice & Fusion (`offline-verified` with mocks; live ASR `blocked`):** Fixed Devanagari weeks (`दो सप्ताह == 14.0`) in `system3/unit_normalizer.py`. Upgraded `system4/contradiction_detector.py` (multi-group identity so `"Brass Kalash"` vs `"Brass Idol"` avoids false conflict; high-stakes sub-material conflict detection), `system4/fuser.py` (atomic write + snapshot-checked auto-resolve), and `system4/resolver.py` (field allowlist + atomic write).
- [x] **Phase 2.6 — Catalogue Draft, Pricing & Approval (`offline-verified`):** Built `system5/catalogue_builder.py` (`CatalogueDraftBuilder`, `PublishGateError`, `LocalListingRecord`), `system6/pricing.py` (`calculate_pricing`, separate `calculate_bulk_tiers`, `validate_price_band`), and API routes (`/api/v1/drafts/*`, `/api/v1/pricing/calculate`).
- [x] **Phase 3.7 — Separate Evaluation Manifests (`offline-verified` harness; real runs `blocked`):** Created `eval/manifests/segmentation_manifest.json`, `eval/manifests/visual_attributes_manifest.json`, and `eval/manifests/voice_wer_manifest.json`. Fixed `eval/system2_eval.py` zero-denominator handling (`review_trigger_recall_pct` / `seal_recall_pct` return `None` when denominator is 0).
- [x] **Phase 3.8 — Durability & Observability (`offline-verified`):** Added `core/store.py` (`DurableStore` — thread-safe SQLite WAL mode for `jobs`, `drafts`, `listings`, `approvals`, `observability_events`). Verified restart survival and idempotent local listing saves in tests.
- [ ] **Phase 4 — Remaining Blueprint Scope (`blocked` / `pending`):** Mapped below with dependencies, acceptance tests, blockers, and smallest next actions.

---

## Nine-System Requirement-to-Evidence Matrix

| System | Requirement / Capability | Status | Evidence (Code / Tests) | Blocker / Next Action |
|---|---|---|---|---|
| **S1 Image Intelligence** | Ingestion, quality gate, polish, shadow composite, faithful ΔE₀₀ | `offline-verified` | `pipeline/stage_*.py`, `orchestrator.py`, `eval/test_phase1_phase2_phase3.py` | Real GPU BiRefNet + SAM 2 weights & human masks needed for `real-run-verified`. |
| **S1 Image Intelligence** | Ground-truth segmentation IoU & Boundary F1 | `blocked` | `stage_h_fidelity.py`, `eval/benchmark_runner.py`, `eval/manifests/segmentation_manifest.json` | 0 human-annotated product masks in repo. Next: annotate ≥20 real photos across craft categories. |
| **S2 Computer Vision** | Typed attribute extraction, ONDC taxonomy grounding, MCQ review | `offline-verified` (mocked VLM) | `system2/*.py`, `eval/test_system2_*.py`, `eval/test_phase1_phase2_phase3.py` | Local host lacks CUDA, `transformers`, `llama_cpp`. Next: run `eval/run_system2_kaggle_eval.py` on GPU. |
| **S2 Computer Vision** | Multi-view same-product consistency check | `pending` | Blueprint Phase 4 | Needs multi-view real dataset + SigLIP weights. |
| **S3 Voice Intelligence** | Audio quality gate, Indic unit normalization (`दो सप्ताह`), immutable archive | `offline-verified` | `system3/audio_quality.py`, `system3/unit_normalizer.py`, `eval/test_system3_voice.py` | Real ASR + consented MR/HI/EN clips needed for WER (`eval/manifests/voice_wer_manifest.json`). |
| **S3 Voice Intelligence** | Live ASR transcription & WER measurement | `blocked` | `eval/manifests/voice_wer_manifest.json` | No audio clips / transcripts / provider credentials in test run. |
| **S3 Voice Intelligence** | TTS voice readback of draft summary | `pending` | Blueprint Phase 4 | Optional UX enhancement after pilot; requires TTS provider selection. |
| **S4 Multimodal Fusion** | Photo-only & photo+voice fusion, provenance, contradiction detection, resolution audit | `offline-verified` | `system4/*.py`, `eval/test_system4_fusion.py`, `eval/test_phase1_phase2_phase3.py` | Real end-to-end validation with live S2 + S3 outputs once GPU/ASR available. |
| **S5 Catalogue Intelligence** | Editable versioned draft, missing-field detection, approval gate, local save | `offline-verified` | `system5/catalogue_builder.py`, `api/server.py` (`/api/v1/drafts/*`), `eval/test_phase1_phase2_phase3.py` | Expanded taxonomy & multilingual catalogue generation (HI/MR) remain Phase 4. |
| **S6 Pricing Intelligence** | Deterministic cost breakdown, min sustainable price, margin, separate bulk tiers | `offline-verified` | `system6/pricing.py`, `POST /api/v1/pricing/calculate`, `eval/test_phase1_phase2_phase3.py` | Market-comp / ML pricing recommendations deferred to Phase 4 (needs historical sales data). |
| **S7 Verification & Integrity** | Honest local vs external status, exact-asset approval, seller scoping, private defaults | `offline-verified` | `api/server.py`, `core/product_master.py`, `eval/test_phase1_phase2_phase3.py` | Real external ONDC Beckn adapter blocked until NP credentials/signing keys exist. |
| **S8 Orchestration & Ops** | GPU lock serialization, non-blocking upload offload, SQLite WAL durability, event logging | `offline-verified` | `core/store.py`, `api/server.py` (`_SYSTEM2_GPU1_LOCKS`, `observability_events`) | Distributed queue (Redis/Celery) & model registry intentionally deferred until load requires them. |
| **S9 Data, Eval & Infra** | Separate manifests, honest runner metrics, reproducible temp-dir tests | `offline-verified` | `eval/manifests/*.json`, `eval/benchmark_runner.py`, `eval/system2_eval.py` | Remote object storage (S3/CDN) & real blind-holdout GPU benchmarks deferred to pilot/Phase 4. |

