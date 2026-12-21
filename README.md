# BazarSetu V3.0 - AI/ML System 01: Product Image Intelligence

> High-throughput, low-latency marketplace image processing optimized for **Dual NVIDIA Tesla T4 GPUs (Turing Compute 7.5, FP16)** on Kaggle.

---

## 1. System 01 Pipeline Architecture (Stages A–H)

```
[ Raw Smartphone Upload ] (JPEG / PNG / WebP)
          │
          ▼
   Stage A: Ingestion ──> Stored in Immutable Product Master (products/{id}/original/)
          │
          ▼
   Stage B: Quality Gate ──> Checks Laplacian Sharpness, Exposure, Framing
          │                  (Emits: BLURRY, TOO_DARK, TOO_BRIGHT, TOO_SMALL, CUT_OFF_FRAME)
          ▼
   Stage C & D: BiRefNet-HR ──> Aspect-Ratio Safe Letterboxed Matting (FP16 on cuda:0 / cuda:1)
          │                      (Fallback: SAM 2 Single-Tap Interactive Refinement)
          ▼
   Stage E: Product Master ──> Immutable Write-Protected Asset Bundle
          │
          ▼
   Stage F: Deterministic Polish ──> Auto White Balance + Bilateral Denoise + Unsharp Mask
          │                          (Governor: Enforces Delta E00 < 3.0 Color Fidelity)
          ▼
   Stage G: Rendering & Grounding ──> 1200x1200 Canvas (72% Dominance) + Anchored Contact Shadow
          │
          ▼
   Stage H: Fidelity Gate ──> Validates CIEDE2000 Delta E00, Boundary F1, and Mask IoU
          │
          ▼
[ Final Marketplace Hero & Thumbnail WebP ] ──> Ready for Seller Approval ("Sahi Hai")
```

---

## 2. Quantitative Acceptance Targets (Definition of Done)

| Metric | Target Gate | Purpose |
| :--- | :--- | :--- |
| **Segmentation Mask IoU** | $\ge 0.94$ | Accurate foreground extraction on cluttered backgrounds |
| **Boundary F1-Score** | $\ge 0.92$ | Preservation of thin jewellery, handloom threads, and filigree |
| **Color Fidelity ($\Delta E_{00}$)** | $< 3.0$ | Strict color preservation of natural dyes, terracotta, and labels |
| **GPU Inference Latency** | $< 400\text{ ms}$ / image | High-throughput FP16 execution on Tesla T4 |
| **Total Turnaround Time** | $< 3.5\text{ s}$ end-to-end | Finished before seller completes voice note recording |

---

## 3. Kaggle Setup Instructions (Dual Tesla T4)

### Step 1: Enable Dual GPUs in Kaggle
In your Kaggle Notebook settings (right sidebar):
* **Accelerator:** `GPU T4 x 2`
* **Internet:** `On`

### Step 2: Run Setup
In a notebook cell:
```bash
!bash kaggle/setup_kaggle.sh
```

### Step 3: Run Inference / Batch Processing
```bash
!python kaggle/run_kaggle.py --input_images /path/to/photo1.jpg /path/to/photo2.jpg --product_id my_artisan_pot
```

### Step 4: Run Held-Out Benchmark Evaluation
```bash
!python eval/benchmark_runner.py --data_dir /kaggle/input/bazarsetu-benchmark/
```

### Step 5: Start Live API Server & Tunnel for Amar's Flutter App
```bash
!python kaggle/start_api_tunnel.py
```
This automatically starts the FastAPI server and launches a free Cloudflare tunnel (`trycloudflare.com`). It will print the public HTTPS URL to copy into Amar's Flutter `.env` (`BPP_BACKEND_URL`).

---

## 4. Directory Structure

```text
V3.0/
├── README.md                          # Project overview & Kaggle quickstart
├── config.py                          # Shared thresholds, device, and storage paths
├── requirements.txt                   # Python dependencies
├── api/                               # FastAPI server & Pydantic contracts
│   ├── schemas.py                     # Request/response schemas across Systems 1–6
│   └── server.py                      # Unified REST API, auth/scoping, locks, persistence
├── core/                              # Shared infrastructure
│   ├── device.py                      # Dual Tesla T4 stream manager & FP16 helpers
│   ├── product_master.py              # Immutable asset bundle layout & audit JSON
│   └── store.py                       # SQLite WAL durable store (jobs, drafts, listings, events)
├── pipeline/                          # System 1 — Product Image Intelligence (Stages A–H)
│   ├── stage_a_ingestion.py           # File validation, hashing, raw storage
│   ├── stage_b_quality.py             # Sharpness, exposure, framing QA gate
│   ├── stage_cd_segmentation.py       # BiRefNet-HR matting + honest GrabCut fallback
│   ├── stage_d_sam2.py                # SAM 2 single-tap interactive refinement
│   ├── stage_f_polish.py              # White balance, gamma, denoise, ΔE₀₀ governor
│   ├── stage_g_rendering.py           # 1200×1200 canvas + contact shadow rendering
│   ├── stage_h_fidelity.py            # Runtime ΔE₀₀ & reference-gated IoU/Boundary F1
│   └── orchestrator.py                # End-to-end Stage A–H coordinator
├── system2/                           # System 2 — Visual Catalog Intelligence (Gemma 4 + SigLIP)
├── system3/                           # System 3 — Voice Intelligence (ASR, quality gate, Indic units)
├── system4/                           # System 4 — Multimodal Fusion, conflicts & audit resolver
├── system5/                           # System 5 — Editable catalogue drafts & approval gate
├── system6/                           # System 6 — Deterministic cost, floor & margin pricing
├── eval/                              # Benchmarks, manifests & automated test suite
│   ├── manifests/                     # Separate segmentation, visual-attribute & voice WER manifests
│   ├── benchmark_runner.py            # System 1 DOD runner (honest coverage/failure reporting)
│   ├── system2_eval.py                # System 2 attribute & release-gate evaluator
│   ├── metrics.py                     # IoU, Boundary F1, ΔE₀₀ implementations
│   └── test_*.py                      # Offline unit, security, concurrency & E2E tests
├── kaggle/                            # Kaggle Dual-T4 setup, batch & tunnel scripts
│   ├── setup_kaggle.sh
│   ├── run_kaggle.py
│   └── start_api_tunnel.py
├── docs/                              # Organized documentation
│   ├── README.md                      # Documentation index
│   ├── specs/                         # Blueprint v1, API contract, System 1 DOD, V3 plan
│   ├── blueprint_execution/           # Implementation status matrix & Kaggle runbook
│   └── learning_ladder/               # Bottom-up codebase study guide (Tiers 1–6)
├── dataset/                           # Curated product attribute dataset & manifest
├── storage/                           # Runtime asset storage (ignored/private by default)
└── archive/                           # Archived bundle snapshots (V3_kaggle_bundle.zip)
```

