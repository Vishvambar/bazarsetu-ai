# Level 6.14 — System 3 Voice & System 4 Fusion Test Suites (`test_system3_voice.py`, `test_system4_fusion.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 6.14 — System 3 & System 4 Offline Test Suites`
- **Strict Prerequisites:** `L4.8` (`System3VoiceEngine`), `L5.5` (`resolve_multimodal_record`), `L6.6` (System 3/4 API routes)
- **Exact Source Scope:**
  - `eval/test_system3_voice.py` (**Lines 1–193**) — `_write_pcm_wav`, `TestSystem3Voice` (4 tests)
  - `eval/test_system4_fusion.py` (**Lines 1–274**) — `_sample_s2`, `_write_wav`, `TestSystem4Fusion` (3 tests)
- **What You Will Own After This Level:**
  1. Understand how synthetic PCM WAV sine waves (`struct.pack("<h", val)`) deterministically test silence, clipping, short duration, and valid speech gates with zero binary fixture files in Git!
  2. Trace the full System 4 end-to-end API test (`404` before data → System 3 upload → `voice_only` fuse → `/resolve` → `human_confirmed` audit log).
  3. Spot missing coverage gaps (`ASRTimeoutError` → `504`, `ASRUpstreamError` → `503`, `Gemma4VoiceExtractor` with loaded LLM, `s2` updated after `vision_only` confirmation!).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Instead of committing heavy `.wav` recordings into Git, both test files synthesize clean little **sine-wave audio clips on the fly in milliseconds**:
- **`test_system3_voice.py`:** Tests immutable audio storage, traversal blocking, `.exe` rejection, silent/short/clipped/fake-OGG rejection, Hindi/Marathi/English unit normalization (`half kilo`, `पाव किलो`, `दो दिवस`, `₹120`), 4-step workflow, and non-overwrite on rejected re-upload.
- **`test_system4_fusion.py`:** Tests all 4 simultaneous contradictions, seller resolution leaving raw S2/S3 files untouched, idempotent re-fusion preserving `human_confirmed`, `vision_only → full_multimodal` upgrade, AND live FastAPI `TestClient` calls to `/system3/voice`, `/system4/fuse`, and `/system4/resolve`!

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Generating Little-Endian 16-bit PCM WAV (`struct.pack("<h", val)`):**
  - `<` = little-endian, `h` = signed 16-bit int (`-32768..32767`).
  - `amplitude=0.25` → clean `-12 dBFS` sine wave (passes!); `amplitude=0.0` → digital silence (`AUDIO_SILENT`); `amplitude=1.0` → clipped/near-peak peaks (`AUDIO_CLIPPED`).
- **`unittest.mock.patch`:** Temporarily replaces `system3.audio_quality.shutil.which` with `return_value=None` to deterministically test the no-`ffprobe` fallback path regardless of whether `ffmpeg` is installed on the dev machine!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
Run offline in `< 0.5s`:
```bash
python3 -m unittest eval/test_system3_voice.py eval/test_system4_fusion.py
```

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

- **`eval/test_system3_voice.py`:**
  1. `test_store_audio_immutable_and_blocks_traversal` (`45–64`): valid `_name.wav` (`64`-char SHA), `../escape` raises `ValueError`, `.exe` raises `ValueError`.
  2. `test_audio_quality_gate_wav_and_compressed` (`66–105`): tests good, silent (`[material]` prefix), short (`0.2s`, `[name]` prefix), clipped (`amplitude=1.0`), bad OGG magic bytes, and good OGG without `ffprobe` (`groq_post_asr`).
  3. `test_unit_normalizer_hindi_marathi_english` (`107–129`): tests `"half kilo brass bowl, 5x5 inch, 3 din, 450 rupaye"`, `"पाव किलो पांढरा तांदूळ, दोन दिवस, ₹120"`, `"adha kilo terracotta pot"`.
  4. `test_engine_4_step_and_quality_rejection_preserves_valid_json` (`131–189`): runs 4 step-labeled clips, checks all fields & `missing_fields == []`, then submits a silent clip and asserts `system3_voice.json` is byte-for-byte unchanged!
- **`eval/test_system4_fusion.py`:**
  1. `test_full_multimodal_detects_all_4_contradictions_and_resolves` (`99–162`): crafts exact clash (`Brown/Terracotta/250g/Diya` vs `Blue/Silk/500g/Silk Saree`), verifies all 4 conflict types + 4 MCQs, resolves 2 conflicts, checks raw `system3_voice.json` still says `["Blue"]`, re-fuses and checks `human_confirmed` & `resolution_audit_log` survive!
  2. `test_partial_vision_only_upgradeable_to_full_multimodal` (`164–207`): fuses Vision only (`skipped_partial_input`), confirms `seller_cost_inr=350.0`, adds Voice with `300.0`, re-fuses → `full_multimodal` / `executed`, price stays `350.0`!
  3. `test_fastapi_system3_and_system4_endpoints` (`209–270`): full `with TestClient(api_server.app)` flow inside temp dir restoring `CONFIG.storage_root` and `api_server.system3_engine` in `finally`.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — `test_fastapi_system3_and_system4_endpoints`
| Step | Line(s) | Call | Asserted Result |
| :---: | :---: | :--- | :--- |
| 1 | `234–235` | `POST /api/v1/system4/fuse/prod_api_s34` | `404` (no S2/S3 yet) |
| 2 | `238–247` | `POST /api/v1/system3/voice/prod_api_s34` | `200`, `normalized_grams == 500.0` |
| 3 | `250–252` | `POST /api/v1/system4/fuse/prod_api_s34` | `200`, `fusion_mode == "voice_only"` |
| 4 | `255–263` | `POST /api/v1/system4/resolve/prod_api_s34` | `200`, `provenance == "human_confirmed"`, log len `1` |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.5`, `L4.1`–`L4.8`, `L5.1`–`L5.5`, `L6.6`.
- **Who Uses This Brick Next (Forward Pointer Only):** Pre-merge CI / local regression verification.

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Didn't test `"दो सप्ताह"` (Devanagari weeks)** or `"500 किलो"` → missed the real bug we caught in `L4.5`!
  2. **Didn't test `ASRTimeoutError` → HTTP `504` or `ASRUpstreamError` → HTTP `503`** in `api/server.py`.
  3. **Didn't test `Brass Kalash` vs `Brass Idol`** → missed the false-positive identity group bug in `L5.2`!
  4. **Tiny nuance in `test_audio_quality_gate_wav_and_compressed` (`amplitude=1.0`):** Pure sine wave only clips `>= 0.99` for ~`9%` of samples (`> 5%` threshold), passing cleanly—good!
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why synthesize WAV files mathematically inside tests instead of committing sample `.wav` fixtures?"*
     **A:** Zero binary bloat in Git, exact parameterized control over duration, RMS amplitude, and clipping ratio, and deterministic cross-platform execution.
  2. **Q:** *"Why use `unittest.mock.patch('system3.audio_quality.shutil.which', return_value=None)`?"*
     **A:** It guarantees the fallback branch (`groq_post_asr`) is tested deterministically on *every* machine, whether or not `ffprobe` is installed locally or in CI.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Run `python3 -m unittest eval/test_system3_voice.py eval/test_system4_fusion.py` and confirm all 7 tests pass in `< 1s`!
- **Rebuild-From-Scratch Target:** Add 3 regression tests: (a) `ASRTimeoutError` → `504`, (b) `ASRUpstreamError` → `503`, and (c) `GroqWhisperProvider` HTTP `403`/non-JSON handling.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `test_full_multimodal_detects_all_4_contradictions_and_resolves` re-read `system3_voice.json` after calling `resolve_multimodal_record()`?
   <details><summary>Reveal Answer</summary>To prove the immutability contract: conflict resolution must modify *only* `system4_multimodal.json`, leaving raw System 2 and System 3 records untouched.</details>
2. **Code-Trace:** Inside `test_system3_voice.py`, what amplitude produces `AUDIO_SILENT` vs `AUDIO_CLIPPED`?
   <details><summary>Reveal Answer</summary>`amplitude=0.0` produces `AUDIO_SILENT`, and `amplitude=1.0` produces `AUDIO_CLIPPED` (lines 77–79).</details>
3. **Production Failure:** A colleague accidentally breaks `eval/test_system4_fusion.py`'s `finally:` block. What breaks for later tests in the same process?
   <details><summary>Reveal Answer</summary>`CONFIG.storage_root` stays pointed at a deleted `TemporaryDirectory` and `api_server.system3_engine` stays bound to the mock ASR provider.</details>

