# Level 4.3 — Audio Quality Gate Part B: `ffprobe` & Post-ASR Verification (`system3/audio_quality.py`, Lines 163–320)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 4.3 — Audio Quality Gate Part B: ffprobe & Post-ASR Gate`
- **Strict Prerequisites:** `L4.2` (`audio_quality.py` Part A)
- **Exact Source Scope:** `system3/audio_quality.py` (**Lines 163–320**) — `_inspect_compressed_with_ffprobe`, `check_pre_asr_quality`, `check_post_asr_quality`.
- **What You Will Own After This Level:**
  1. Trace the 3-tier **graceful degradation strategy** for audio QA (`wav_pcm` → `ffprobe_pcm` → `groq_post_asr`) when `ffprobe` isn't installed.
  2. Understand how **post-ASR quality checks** catch silent/music/noise clips that slipped past container header checks on compressed `.m4a`/`.ogg` files.
  3. Spot real subprocess/security details (safe list-form `subprocess.run`, `timeout=10`, why `ffprobe_pcm` mode name is slightly misleading).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Part A handled raw `.wav` files directly. But Android and iOS phones usually record **compressed `.m4a`, `.ogg`, or `.mp3`**. Python can't read their waveforms natively, so Part B uses a smart two-step fallback:
1. If `ffprobe` is installed on the server, run it quickly (with a 10-second timeout) to verify the file isn't corrupt and lasts at least `0.5s`.
2. If `ffprobe` isn't installed, let the file through pre-ASR with a note (`"groq_post_asr"`) and verify *after* Groq Whisper transcribes it (`no_speech_prob <= 0.85` and non-empty text!).

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`shutil.which("ffprobe")`:** Checks whether the external binary exists on `$PATH` before calling `subprocess.run`, preventing `FileNotFoundError`.
- **Safe `subprocess.run([bin, ...])` (No `shell=True`!):** Passing an argument list bypasses the shell completely, making **command injection impossible** even with weird filenames.
- **Pydantic `.model_copy(update={...})`:** Creates a clean updated copy of `base_report` for post-ASR telemetry without mutating the original pre-ASR report object.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `_inspect_compressed_with_ffprobe(audio_path: Path, size: int, step_label) -> Optional[AudioQualityReport]` (`None` if `ffprobe` missing or errored unexpectedly).
- `check_pre_asr_quality(audio_path: Path, step_label=None) -> AudioQualityReport` (handles missing, empty, `>= 25 MB`, unsupported ext, bad magic bytes, WAV, compressed).
- `check_post_asr_quality(base_report, transcript_text, duration=None, no_speech_prob=None, step_label=None) -> AudioQualityReport`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### `_inspect_compressed_with_ffprobe`
```python
# Lines 164–214
def _inspect_compressed_with_ffprobe(audio_path, size, step_label) -> Optional[AudioQualityReport]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    prefix = _step_prefix(step_label)
    try:
        proc = subprocess.run(
            [ffprobe_bin, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(audio_path)],
            capture_output=True, text=True, timeout=10,
        )
        if proc.returncode != 0:
            return AudioQualityReport(passed=False, quality_code="AUDIO_CORRUPT", ..., quality_gate_mode="ffprobe_pcm", file_size_bytes=size)
        info = json.loads(proc.stdout or "{}")
        dur_str = info.get("format", {}).get("duration")
        duration = float(dur_str) if dur_str is not None else None
        if duration is not None and duration < MIN_DURATION_SECONDS:
            return AudioQualityReport(passed=False, quality_code="AUDIO_TOO_SHORT", ..., duration_seconds=round(duration, 3))
        return AudioQualityReport(passed=True, quality_code="OK", ..., quality_gate_mode="ffprobe_pcm", duration_seconds=round(duration, 3) if duration is not None else None)
    except Exception:
        return None
```
- Notice `quality_gate_mode="ffprobe_pcm"` is slightly misnamed—it only inspects container **duration/headers**, *not* PCM loudness/clipping!

#### `check_pre_asr_quality` & `check_post_asr_quality`
```python
# Lines 217–320
def check_pre_asr_quality(audio_path, step_label=None) -> AudioQualityReport:
    if not audio_path.exists(): ...  # AUDIO_EMPTY
    size = audio_path.stat().st_size
    if size <= 0: ...                # AUDIO_EMPTY
    if size >= MAX_AUDIO_BYTES: ...  # AUDIO_TOO_LARGE
    ext = audio_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS: ... # AUDIO_UNSUPPORTED_FORMAT
    with open(audio_path, "rb") as f:
        header = f.read(16)
    if not _check_magic_bytes(header, ext): ... # AUDIO_CORRUPT
    if ext == ".wav":
        return _inspect_wav(audio_path, size, step_label)
    ffprobe_report = _inspect_compressed_with_ffprobe(audio_path, size, step_label)
    if ffprobe_report is not None:
        return ffprobe_report
    return AudioQualityReport(passed=True, quality_code="OK", ..., quality_gate_mode="groq_post_asr", file_size_bytes=size)

def check_post_asr_quality(base_report, transcript_text, duration=None, no_speech_prob=None, step_label=None) -> AudioQualityReport:
    resolved_dur = base_report.duration_seconds if base_report.duration_seconds is not None else duration
    if resolved_dur is not None and resolved_dur < MIN_DURATION_SECONDS:
        return base_report.model_copy(update={"passed": False, "quality_code": "AUDIO_TOO_SHORT", ...})
    if (no_speech_prob is not None and no_speech_prob > POST_ASR_NO_SPEECH_THRESHOLD) or not transcript_text.strip():
        return base_report.model_copy(update={"passed": False, "quality_code": "AUDIO_NO_SPEECH", ...})
    return base_report.model_copy(update={"duration_seconds": round(resolved_dur, 3) if resolved_dur is not None else None})
```
- **Lines 292:** Prefers local `base_report.duration_seconds` over ASR-returned `duration` when both exist.
- **Line 303:** Rejects Whisper hallucinations on silence/noise (`no_speech_prob > 0.85` OR blank transcript).

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — `.m4a` Recording on Server Without `ffprobe`
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `258–266` | Size + ext + magic bytes (`ftyp`) | Pass | Valid container |
| 2 | `272` | `_inspect_compressed_with_ffprobe` | `None` | `ffprobe` not installed |
| 3 | `276` | Pre-ASR return | `passed=True, quality_gate_mode="groq_post_asr"` | Defers speech check to Whisper |
| 4 | `303–319` | `check_post_asr_quality(..., "brass diya", 2.3, 0.08)` | `passed=True, duration_seconds=2.3` | Clear speech confirmed |

#### Failure Path — Whisper Returns Hallucinated Text With `no_speech_prob=0.93`
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `303` | `0.93 > 0.85` | `passed=False, quality_code="AUDIO_NO_SPEECH"` | Rejects non-speech noise clip |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L4.2` (`audio_quality.py` Part A).
- **Who Uses This Brick Next (Forward Pointer Only):** `L4.8` (`system3/engine.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Graceful `ffprobe` optional fallback vs hard failure when `ffmpeg` isn't installed:* Lets lightweight containers and unit tests work seamlessly while catching silent/noise clips post-ASR.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **`except Exception: return None` swallows `TimeoutExpired` and `JSONDecodeError` (line 213):** A malicious crafted `.m4a` that hangs `ffprobe` for 10s silently *passes* pre-ASR as `"groq_post_asr"` and gets sent to Groq anyway!
  2. **Doesn't verify `info["streams"]` actually contains an `audio` stream:** A video-only `.mp4` renamed `.m4a` has `ftyp` magic bytes and `duration=5.0` and passes `ffprobe`!
  3. **Doesn't check `avg_logprob` in `check_post_asr_quality`:** `ASRTranscriptSegment` stores `avg_logprob`, yet only `no_speech_prob` is gated.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is `subprocess.run([ffprobe_bin, ..., str(audio_path)])` much safer than `os.system(f'ffprobe {audio_path}')`?"*
     **A:** Passing a list bypasses `/bin/sh`, preventing shell metacharacters (`;`, `$(...)`, backticks) in filenames from causing arbitrary command execution.
  2. **Q:** *"Why does `except Exception: return None` after a `subprocess.TimeoutExpired` create a fail-open bug?"*
     **A:** If a malformed file causes `ffprobe` to hang until timeout, returning `None` falls through to `"groq_post_asr"` (`passed=True`) instead of failing closed as `"AUDIO_CORRUPT"`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Pass a `base_report` with `passed=True` and `transcript_text="   "` (whitespace only) to `check_post_asr_quality()`. Confirm `quality_code == "AUDIO_NO_SPEECH"`.
- **Rebuild-From-Scratch Target:** Rewrite `_inspect_compressed_with_ffprobe` to (a) check at least one stream has `codec_type == "audio"`, and (b) fail closed on `TimeoutExpired` / `JSONDecodeError`.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** What is the purpose of `check_post_asr_quality` when `check_pre_asr_quality` already passed?
   <details><summary>Reveal Answer</summary>It catches clips that passed container/header checks (or `.m4a`/`.mp3` files without `ffprobe`) yet contain only silence, background noise, or music (`no_speech_prob > 0.85` or empty transcript).</details>
2. **Code-Trace:** If `audio_path` is a `26 MB` `.wav` file, what `quality_code` does `check_pre_asr_quality` return?
   <details><summary>Reveal Answer</summary>`"AUDIO_TOO_LARGE"` (`size >= MAX_AUDIO_BYTES`, line 239).</details>
3. **Production Failure:** Someone uploads a `.mp4` video file containing no audio track renamed to `clip.m4a`. Does `_inspect_compressed_with_ffprobe` catch it?
   <details><summary>Reveal Answer</summary>No—it passes `-show_streams` to `ffprobe` (line 178) but never checks whether any stream has `codec_type == "audio"`.</details>

