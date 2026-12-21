# Manual Verification & Kaggle Runbook (Remaining Work)

Everything in this guide requires resources unavailable in the local CPU-only environment: **CUDA GPU (Kaggle T4x2)**, **human-annotated masks**, **consented artisan voice clips**, or **live external credentials**.

---

## Step 1 — Pull This Branch on Kaggle & Verify Environment

```bash
git fetch origin
git checkout feat/blueprint-v1-phases-1-3
git pull origin feat/blueprint-v1-phases-1-3

# Verify GPU & required ML packages
python3 -c "import torch, cv2; print('cuda:', torch.cuda.is_available(), 'count:', torch.cuda.device_count(), 'cv2:', cv2.__version__)"
python3 -c "import transformers, llama_cpp, sam2; print('ML deps OK')"
```

First run the offline regression suite on Kaggle too (confirms no environment drift):
```bash
python3 -m unittest \
  eval.test_product_master_security \
  eval.test_system2_engine \
  eval.test_system2_eval \
  eval.test_system2_steps5_6 \
  eval.test_system2_api_concurrency \
  eval.test_system3_voice \
  eval.test_system4_fusion \
  eval.test_phase1_phase2_phase3
```
**Pass criteria:** `Ran 33 tests ... OK`.

---

## Step 2 — System 1 Real GPU Image Verification (BiRefNet-HR + SAM 2)

### 2A. Smoke Benchmark on Synthetic Shapes
```bash
python3 eval/benchmark_runner.py \
  --data_dir storage/benchmark_data \
  --report_out eval/reports/s1_kaggle_synthetic.json
```
Check in `eval/reports/s1_kaggle_synthetic.json`:
- `models_used` reports `BiRefNet-HR` (or `BiRefNet`), **NOT** `GrabCut-Fallback`.
- `attempted`, `completed`, `failed`, `scored_count`, `label_coverage`, and `delta_e00` are populated honestly.
- **Important:** Do NOT report synthetic shape IoU/F1 as real product accuracy.

### 2B. Real Product Segmentation Benchmark (Requires Human Masks)
1. Annotate **≥ 20 real artisan photos** (pottery, brass, silk/handloom, woodcraft, jewellery) with binary ground-truth masks (`<stem>_mask.png`).
2. Split by `product_id` (keep a blind holdout set out of tuning) and record entries in `eval/manifests/segmentation_manifest.json`.
3. Run:
   ```bash
   python3 eval/benchmark_runner.py \
     --data_dir <path_to_labeled_real_masks> \
     --report_out eval/reports/s1_kaggle_real_masks.json
   ```
**Pass criteria:** `failed == 0`, `scored_count == attempted`, `mask_iou >= 0.94`, `boundary_f1 >= 0.92`, `delta_e00 < 3.0`, `gpu_inference_latency_ms < 400`.

### 2C. Visual Spot Check (Manual)
Inspect at least 5 real outputs in `storage/products/<id>/marketplace/`:
- Dark input is brightened without hue shift.
- Contact shadow sits naturally directly underneath the product (core darker than diffuse).
- No floating `alpha=1` dust speckles shifting the crop.
- Multi-angle batch preserves order and approves only the requested `asset_id`.

---

## Step 3 — System 2 Real GPU Evaluation (Gemma 4 12B + SigLIP)

1. Generate real System 1 golden renders for the 43-product / 52-image attribute dataset:
   ```bash
   python3 eval/prepare_system2_golden.py
   ```
2. Run the real GPU evaluation harness:
   ```bash
   python3 eval/run_system2_kaggle_eval.py
   ```
3. Run the full-stack API + GPU lock verification:
   ```bash
   python3 eval/verify_system2_kaggle_fullstack.py
   ```
**Pass criteria:**
- `schema_validity_pct == 100.0`
- `seal_hallucination_count == 0`
- `domain_accuracy_pct >= 95.0`
- `p95_latency_ms <= 8500.0`
- `"Carved Sandalwood Box"` stays in `ONDC:RET16` (not misrouted to footwear `RET12`).
- Record the saved report path and update `docs/blueprint_execution/01_IMPLEMENTATION_STATUS.md` from `offline-verified` → `real-run-verified`.

---

## Step 4 — System 3 Real Voice & WER Verification (Blocked Until Data + Key)

1. Collect **consented** voice clips in **Hindi (`hi`), Marathi (`mr`), and English (`en`)** covering:
   - Product name, material, price, dimensions, and production time (e.g. `दो सप्ताह` → `14` days).
   - Edge cases: noisy clip, silent clip, very short clip.
2. Add human-verified reference transcripts and split by `speaker_id` in `eval/manifests/voice_wer_manifest.json`.
3. Configure ASR provider credentials in Kaggle secrets (never commit `.env`), then run real transcription & compute WER per language on the blind speaker holdout set.
**Pass criteria:**
- Silent/corrupt audio rejected with clear quality code (never silently accepted).
- Valid transcripts normalize units accurately and trigger `conflict_material_family` in System 4 when contradicting vision.

---

## Step 5 — Live Seller E2E API Smoke Test (Photo + Optional Voice → Local Save)

Start the API server on Kaggle (keep private; do not expose unauthenticated public tunnels):
```bash
uvicorn api.server:app --host 127.0.0.1 --port 8000
```
Exercise the real flow with `curl` (include `-H "X-Seller-Id: test_artisan_1"`):
1. `POST /api/v1/bpp/studio-image` (upload real phone photo)
2. `POST /api/v1/system2/analyze` → poll `GET /api/v1/system2/status/{product_id}` until `completed`
3. *(Optional)* `POST /api/v1/system3/voice/{product_id}` (upload real voice clip)
4. `POST /api/v1/drafts/{product_id}` (auto-runs System 4 fuse + attaches `CostBreakdownInput`)
5. If any high-severity conflict exists, confirm `POST /api/v1/drafts/{product_id}/approve` returns **HTTP `409 Conflict`**.
6. Resolve conflict via `POST /api/v1/system4/resolve/{product_id}` and refresh draft via `POST /api/v1/drafts/{product_id}`.
7. Approve exact version: `POST /api/v1/drafts/{product_id}/approve` with `{"expected_version": <v>}`.
8. Save locally twice: `POST /api/v1/drafts/{product_id}/save-local` → confirm both return `LOCAL_LISTING_SAVED` and `external_marketplace_status: "NOT_SUBMITTED"`.
9. Restart uvicorn and call `GET /api/v1/bpp/listings` + `GET /api/v1/observability/events` → confirm data persisted in SQLite (`bazarsetu.db`) with no duplicates.

---

## Step 6 — Deferred Phase 4 Backlog (After Pilot Verification)

Do **not** start these until Steps 1–5 are green:
- **External ONDC Beckn Adapter:** Requires NP onboarding, signing keys, and sandbox credentials.
- **Expanded Taxonomy & Multilingual Output (HI/MR drafts):** Add after verifying core category accuracy.
- **TTS Voice Readback:** Optional UX feature for confirming drafts aloud.
- **Multi-View Same-Product Consistency Check:** Verify front/back/side photos belong to the same SKU via SigLIP.
- **ML / Market-Comp Pricing:** Requires real historical sales data (deterministic cost/margin is already live).
- **Scale Infra (Redis/Celery, S3/CDN, MLflow):** Only add when concurrent traffic or multi-host deployment justifies it.

