# Level 4.8 — System 3 Voice Orchestrator Engine (`system3/engine.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 4.8 — System 3 Voice Orchestrator Engine (system3/engine.py)`
- **Strict Prerequisites:** `L1.2` (`CONFIG`), `L1.5` (`ProductMasterManager.store_audio`), `L4.1`–`L4.7` (all System 3 modules)
- **Exact Source Scope:** `system3/engine.py` (**Lines 1–210**) — `UploadedClipInput`, `System3VoiceEngine` (`__init__`, `archive_and_transcribe`, `extract_and_persist`, `process_clips`).
- **What You Will Own After This Level:**
  1. Explain the **two-phase split** (`archive_and_transcribe` vs `extract_and_persist`)—specifically designed so slow Groq HTTP I/O **never holds FastAPI's GPU 1 lock**!
  2. Trace how `quality_rejected` clips are safely archived for auditing **without overwriting** a previously valid `metadata/system3_voice.json`.
  3. Catch real multi-clip edge cases (fail-fast stopping on clip 0, `dict` overwrite if two clips share the same `step_label`).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
`System3VoiceEngine` is the **voice studio coordinator** connecting every System 3 brick from `L4.1`–`L4.7`. Notice why it splits work into **two separate rooms**:
- **Room 1 (`archive_and_transcribe` — NO GPU lock!):** Locks each raw clip in `audio/` (`0o444`), runs pre-ASR checks, calls Groq Whisper over the internet, and runs post-ASR checks. Waiting 2 seconds for Groq never blocks GPU 1's image-analysis queue!
- **Room 2 (`extract_and_persist` — acquires GPU lock *only* if Gemma 4 is loaded):** Joins transcripts, extracts structured attributes, runs deterministic unit/price math (`unit_normalizer`), computes remaining `missing_fields`, and writes `metadata/system3_voice.json`.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Lock-Scope Minimization (Critical Systems Pattern):** Never hold a scarce mutex (`gpu1_lock`) across unrelated network I/O (Groq HTTP)! Splitting Phase 1 (I/O) from Phase 2 (GPU compute) prevents head-of-line blocking under concurrent uploads.
- **Fail-Safe Non-Overwrite Invariant:** If an artisan already recorded a good clip and later accidentally uploads a silent clip, `archive_and_transcribe` returns `rejected` immediately and **never touches** the existing valid `system3_voice.json`!
- **`dict.fromkeys(...)` Order-Preserving Deduplication:** `"+".join(dict.fromkeys(gate_modes))` cleanly produces `"wav_pcm+groq_post_asr"` for mixed `.wav` + `.m4a` uploads while preserving order.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `UploadedClipInput`: `source_path: Path`, `step_label: Optional[str] = None`, `language_hint: Optional[str] = None`.
- `archive_and_transcribe(product_id, clips) -> tuple[Optional[VoiceIntelligenceOutput], List[ASRTranscriptSegment], Dict[str, str], Optional[str]]`.
- `extract_and_persist(product_id, segments, step_transcripts, detected_language) -> VoiceIntelligenceOutput` (writes `storage/products/{product_id}/metadata/system3_voice.json`).
- `process_clips(product_id, clips) -> VoiceIntelligenceOutput` (convenience wrapper running Phase 1 → Phase 2).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Phase 1: `archive_and_transcribe`
```python
# Lines 52–149 (core flow)
    def archive_and_transcribe(self, product_id: str, clips: Sequence[UploadedClipInput]):
        if not clips:
            return VoiceIntelligenceOutput(product_id=product_id, status="quality_rejected", quality_code="AUDIO_EMPTY", ...), [], {}, None

        segments = []
        step_transcripts = {}
        detected_language = None

        for idx, clip in enumerate(clips):
            clip_id = f"clip_{idx}_{uuid.uuid4().hex[:8]}"
            archived_path, sha256 = self.master_manager.store_audio(product_id, clip.source_path, clip_id, clip.step_label)

            pre_report = check_pre_asr_quality(archived_path, step_label=clip.step_label)
            if not pre_report.passed:
                segments.append(ASRTranscriptSegment(step_label=clip.step_label, audio_path=str(archived_path), sha256=sha256, quality_report=pre_report))
                return VoiceIntelligenceOutput(..., status="quality_rejected", quality_code=pre_report.quality_code, ...), segments, step_transcripts, detected_language

            asr_res = self.asr_provider.transcribe(archived_path, language=clip.language_hint, step_label=clip.step_label)
            post_report = check_post_asr_quality(pre_report, asr_res.text, asr_res.duration, asr_res.no_speech_prob, clip.step_label)
            segments.append(ASRTranscriptSegment(..., quality_report=post_report))

            if not post_report.passed:
                return VoiceIntelligenceOutput(..., status="quality_rejected", quality_code=post_report.quality_code, ...), segments, step_transcripts, detected_language

            if asr_res.language and not detected_language:
                detected_language = asr_res.language
            if clip.step_label:
                step_transcripts[clip.step_label] = asr_res.text

        return None, segments, step_transcripts, detected_language
```
- **Lines 79–85:** Archives raw audio *before* QA—preserving bad clips for debugging audio failure rates later.
- **Lines 143–146:** Records the first detected language across clips and stores per-step transcripts.

#### Phase 2: `extract_and_persist` & `process_clips`
```python
# Lines 151–210
    def extract_and_persist(self, product_id, segments, step_transcripts, detected_language) -> VoiceIntelligenceOutput:
        full_transcript = ". ".join(s.text for s in segments if s.text).strip()
        extracted = self.extractor.extract(product_id, full_transcript, step_transcripts, detected_language)
        normalized = normalize_voice_attributes(extracted, full_transcript)

        gate_modes = [s.quality_report.quality_gate_mode for s in segments]
        gate_mode = gate_modes[0] if len(set(gate_modes)) == 1 and gate_modes else "+".join(dict.fromkeys(gate_modes))

        final_out = normalized.model_copy(update={
            "clips": segments, "quality_gate_mode": gate_mode or "wav_pcm",
            "detected_language": detected_language or normalized.detected_language,
            "transcript": full_transcript,
        })
        final_out = final_out.model_copy(update={"missing_fields": compute_missing_fields(final_out)})

        dirs = self.master_manager.init_bundle(product_id)
        out_path = resolve_within_base(dirs["metadata"], "system3_voice.json")
        out_path.write_text(json.dumps(final_out.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
        return final_out

    def process_clips(self, product_id, clips):
        rejected, segments, step_transcripts, detected_language = self.archive_and_transcribe(product_id, clips)
        if rejected is not None:
            return rejected
        return self.extract_and_persist(product_id, segments, step_transcripts, detected_language)
```
- **Line 182:** Recomputes `missing_fields` *after* `normalize_voice_attributes` fills in `weight_or_quantity`, `dimensions`, and `seller_cost_inr`—crucial so fields solved by the unit normalizer aren't falsely flagged missing!
- **Line 187:** `ensure_ascii=False` preserves Devanagari transcripts cleanly inside `system3_voice.json`.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — 2-Clip Upload (`name` + `pricing`)
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `79–146` | `archive_and_transcribe` | Archives 2 clips, transcribes both, returns `(None, [seg0, seg1], {"name":..., "pricing":...}, "hi")` | No GPU lock held |
| 2 | `159` | `full_transcript` | `"Terracotta Diya. 250 rupaye"` | Joined by `". "` |
| 3 | `160–166` | `extract` → `normalize` | `product_name="Terracotta Diya"`, `seller_cost_inr=250.0` | Unit normalizer populates price |
| 4 | `182–188` | Recompute `missing_fields` & persist | Writes `metadata/system3_voice.json` | Valid saved output |

#### Failure Path — Clip 1 Passes, Clip 2 Is Silent (Existing Good JSON Preserved!)
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `87–106` | Clip 2 fails `AUDIO_SILENT` | Returns `rejected` immediately | Doesn't call Groq on silent clip |
| 2 | `204–205` | `process_clips` returns `rejected` | `system3_voice.json` **untouched!** | Previous valid data protected |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`CONFIG`), `L1.5` (`ProductMasterManager`), `L4.1`–`L4.7`. *(Package re-export: `system3/__init__.py`.)*
- **Who Uses This Brick Next (Forward Pointer Only):** `L6.2` & `L6.6` (`api/server.py`), `L6.14` (`test_system3_voice.py`, `test_system4_fusion.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Two-phase `archive_and_transcribe` / `extract_and_persist` vs single monolithic method:* Keeps GPU 1 completely free during multi-second network ASR calls!
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Duplicate `step_label` overwrites silently (line 146):** If two clips both pass `step_label="material"`, the second overwrites `step_transcripts["material"]` (though both appear in `full_transcript`).
  2. **Non-atomic write (line 186):** `out_path.write_text(...)` directly instead of `.tmp` + `replace()`.
  3. **Fail-fast loses per-clip errors for later clips:** If clip 1 and clip 2 are both bad, only clip 1 is reported—seller must re-upload twice to learn about clip 2.
  4. **Orphaned rejected audio files accumulate:** Valid or invalid, clips stay in `audio/` forever with no retention/cleanup policy.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why split `System3VoiceEngine` into `archive_and_transcribe()` and `extract_and_persist()` instead of putting `async with gpu1_lock:` around `process_clips()`?"*
     **A:** Wrapping network I/O (up to 25s Groq HTTP call!) inside `gpu1_lock` would stall every concurrent System 2 visual inference on GPU 1 for zero reason. Splitting phases ensures the lock wraps *only* the ~0.5s LLM text-extraction step.
  2. **Q:** *"Why recompute `missing_fields` at line 182 when `extractor.extract()` already populated it?"*
     **A:** `RuleBasedVoiceExtractor` and `Gemma4VoiceExtractor` run *before* `normalize_voice_attributes()`. Any `weight_or_quantity`, `dimensions`, or `seller_cost_inr` extracted by deterministic regexes would otherwise stay wrongly listed in `missing_fields`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Save a valid `system3_voice.json` for `prod_demo`, then call `process_clips("prod_demo", [silent_wav_clip])`. Confirm it returns `status="quality_rejected"` while the previously saved `system3_voice.json` remains byte-for-byte identical!
- **Rebuild-From-Scratch Target:** Upgrade line 186 to atomic `.tmp` + `replace()` and collect *all* failing clips' error reports before returning `quality_rejected`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why is `store_audio` called *before* `check_pre_asr_quality`?
   <details><summary>Reveal Answer</summary>Archiving raw failed audio preserves real-world mic/noise samples for QA threshold tuning and debugging—while `system3_voice.json` itself is only written when quality passes.</details>
2. **Code-Trace:** If two clips have `quality_gate_mode` values `["wav_pcm", "wav_pcm"]` vs `["wav_pcm", "groq_post_asr"]`, what is `final_out.quality_gate_mode`?
   <details><summary>Reveal Answer</summary>`"wav_pcm"` in the first case, and `"wav_pcm+groq_post_asr"` in the second case (line 170).</details>
3. **Production Failure:** A seller submits 2 clips—clip 0 is valid, clip 1 fails `AUDIO_SILENT`—for a product with an existing valid `system3_voice.json`. Does `system3_voice.json` get overwritten?
   <details><summary>Reveal Answer</summary>No! `archive_and_transcribe` returns `rejected` immediately and `extract_and_persist` is never called.</details>

