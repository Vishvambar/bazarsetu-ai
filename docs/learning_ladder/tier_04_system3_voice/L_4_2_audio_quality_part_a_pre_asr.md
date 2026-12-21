# Level 4.2 — Audio Quality Gate Part A: Magic Bytes, PCM dBFS & WAV Inspector (`system3/audio_quality.py`, Lines 1–162)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 4.2 — Audio Quality Gate Part A: Pre-ASR WAV & PCM Checks`
- **Strict Prerequisites:** `L4.1` (`AudioQualityReport`)
- **Exact Source Scope:** `system3/audio_quality.py` (**Lines 1–162**) — thresholds, `SUPPORTED_EXTENSIONS`, `_step_prefix`, `_check_magic_bytes`, `_analyze_pcm_samples`, `_inspect_wav`.
- **What You Will Own After This Level:**
  1. Explain **magic-byte file-header verification** (why checking `.wav`/`.mp3`/`.ogg`/`.m4a` extensions alone is unsafe!).
  2. Derive **RMS dBFS** ($20 \log_{10}(\text{rms})$) for silence detection (`< -50 dBFS`) and clipping ratio (`>= 5%` samples near `±1.0`).
  3. Trace how stdlib `wave` + NumPy decode 8-bit unsigned, 16-bit signed, and 32-bit signed PCM audio cleanly.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Before paying Groq Whisper to transcribe an artisan's voice clip, Part A acts like a **recording engineer checking the tape**:
1. Is it actually an audio file (not a text file renamed `.wav`)? → **Magic bytes**.
2. Is it at least half a second long (`>= 0.5s`)? → **Not an accidental tap**.
3. Is it dead silent (phone mic covered / muted)? → **RMS loudness `< -50 dBFS`**.
4. Is it violently distorted/screaming into the mic? → **Clipping `>= 5%` samples pinned at max volume**.

If any check fails, the seller gets instant plain-English retry guidance *without* spending an API call.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Magic Bytes (File Signatures):** True binary formats always start with fixed header bytes:
  - WAV: bytes `0..3 == b"RIFF"` AND bytes `8..11 == b"WAVE"`
  - OGG: bytes `0..3 == b"OggS"`
  - M4A/MP4: bytes `4..7 == b"ftyp"`
  - MP3: bytes `0..2 == b"ID3"` OR sync frame bits `(b[0] == 0xFF and (b[1] & 0xE0) == 0xE0)`
- **RMS dBFS (Decibels relative to Full Scale):**
  - Full-scale digital audio spans `[-1.0, +1.0]`.
  - $\text{RMS} = \sqrt{\frac{1}{N}\sum x_i^2}$ measures effective loudness.
  - $\text{dBFS} = 20 \log_{10}(\max(\text{RMS}, 10^{-10}))$.
  - `0 dBFS` = maximum loudness; `-50 dBFS` = very quiet/silent room (`rms ≈ 0.00316`).
- **8-bit WAV Unsigned Trap:** Standard 16/32-bit WAV PCM samples are **signed** (centered at `0`), whereas 8-bit WAV PCM is **unsigned `uint8`** (centered at `128`)! Subtracting `128.0` re-centers it to `[-128, +127]`.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- Constants: `MAX_AUDIO_BYTES=25MB`, `MIN_DURATION_SECONDS=0.5`, `SILENCE_RMS_DBFS_THRESHOLD=-50.0`, `CLIPPING_SAMPLE_RATIO_THRESHOLD=0.05`, `POST_ASR_NO_SPEECH_THRESHOLD=0.85`, `SUPPORTED_EXTENSIONS=frozenset({".wav", ".m4a", ".ogg", ".mp3"})`.
- `_check_magic_bytes(header: bytes, ext: str) -> bool`.
- `_analyze_pcm_samples(samples: np.ndarray, max_val: float, duration: float, mode: str, size: int, step_label) -> AudioQualityReport`.
- `_inspect_wav(audio_path: Path, size: int, step_label) -> AudioQualityReport`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Constants & Magic-Byte Signature Validator
```python
# Lines 21–48
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MIN_DURATION_SECONDS = 0.5
SILENCE_RMS_DBFS_THRESHOLD = -50.0
CLIPPING_SAMPLE_RATIO_THRESHOLD = 0.05
POST_ASR_NO_SPEECH_THRESHOLD = 0.85
SUPPORTED_EXTENSIONS = frozenset({".wav", ".m4a", ".ogg", ".mp3"})

def _step_prefix(step_label: Optional[str]) -> str:
    return f"[{step_label}] " if step_label else ""

def _check_magic_bytes(header: bytes, ext: str) -> bool:
    if ext == ".wav":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    if ext == ".ogg":
        return len(header) >= 4 and header[:4] == b"OggS"
    if ext == ".m4a":
        return len(header) >= 8 and header[4:8] == b"ftyp"
    if ext == ".mp3":
        if len(header) >= 3 and header[:3] == b"ID3":
            return True
        if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
            return True
        return False
    return False
```
- **Line 21:** Matches Groq Whisper's 25 MB upload limit (`< 25 MB` enforced in Part B).
- **Line 30:** Prepends `"[pricing] "` to seller error messages when multi-clip uploads fail on one specific step—huge UX win!

#### PCM Loudness/Clipping Analyzer & WAV Decoder
```python
# Lines 50–162 (key logic)
def _analyze_pcm_samples(samples, max_val, duration, mode, size, step_label) -> AudioQualityReport:
    prefix = _step_prefix(step_label)
    if duration < MIN_DURATION_SECONDS:
        return AudioQualityReport(passed=False, quality_code="AUDIO_TOO_SHORT", ...)
    if samples.size == 0:
        return AudioQualityReport(passed=False, quality_code="AUDIO_EMPTY", ...)

    norm = samples.astype(np.float64) / max_val
    rms = float(np.sqrt(np.mean(norm ** 2)))
    peak = float(np.max(np.abs(norm)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-10))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-10))

    if rms_dbfs < SILENCE_RMS_DBFS_THRESHOLD:
        return AudioQualityReport(passed=False, quality_code="AUDIO_SILENT", ...)

    clipped_ratio = float(np.mean(np.abs(norm) >= 0.99))
    if clipped_ratio >= CLIPPING_SAMPLE_RATIO_THRESHOLD:
        return AudioQualityReport(passed=False, quality_code="AUDIO_CLIPPED", ...)

    return AudioQualityReport(passed=True, quality_code="OK", ...)

def _inspect_wav(audio_path, size, step_label) -> AudioQualityReport:
    try:
        with wave.open(str(audio_path), "rb") as wf:
            n_channels, sampwidth, framerate, n_frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
            if framerate <= 0 or n_channels <= 0:
                return AudioQualityReport(passed=False, quality_code="AUDIO_CORRUPT", ...)
            duration = n_frames / float(framerate)
            raw_frames = wf.readframes(n_frames)
    except Exception:
        return AudioQualityReport(passed=False, quality_code="AUDIO_CORRUPT", ...)

    if sampwidth == 1:
        samples = np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float64) - 128.0; max_val = 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw_frames, dtype=np.int16); max_val = 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw_frames, dtype=np.int32); max_val = 2147483648.0
    else:
        return AudioQualityReport(passed=False, quality_code="AUDIO_CORRUPT", ...)  # e.g., 24-bit WAV!

    return _analyze_pcm_samples(samples, max_val, duration, "wav_pcm", size, step_label)
```
- **Lines 141–159:** Note `sampwidth == 3` (**24-bit studio WAV**) hits the `else` branch and returns `"AUDIO_CORRUPT"` (`Unsupported WAV bit depth (24-bit)`). Good to know!
- **Lines 73–77:** `max(rms, 1e-10)` avoids `ValueError: math domain error` on digital silence (`log10(0)`).

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Clear 2.0s 16 kHz 16-bit Mono WAV
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `36` | `_check_magic_bytes(hdr, ".wav")` | `True` | `RIFF....WAVE` matches |
| 2 | `129` | `duration = 32000 / 16000.0` | `2.0 s` | `>= 0.5 s` |
| 3 | `74–78` | `rms_dbfs` | `-18.4 dBFS` | `>= -50.0 dBFS` |
| 4 | `90` | `clipped_ratio` | `0.002` | `< 0.05` → `OK` |

#### Failure Path — Silent WAV & 24-Bit WAV
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `79–88` | All-zero 2s WAV (`rms=0`) | `rms_dbfs=-200.0 < -50.0` → `AUDIO_SILENT` | `max(0, 1e-10)` prevents crash |
| 2 | `153–159` | 24-bit WAV (`sampwidth=3`) | `AUDIO_CORRUPT` ("Unsupported WAV bit depth") | Only 1, 2, 4 byte widths supported |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L4.1` (`AudioQualityReport`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L4.3` (`audio_quality.py` Part B).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Stdlib `wave` + NumPy vs requiring `torchaudio`/`librosa`:* Zero heavy audio dependency installs for simple WAV QA!
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **24-bit WAV (`sampwidth=3`) rejected as corrupt** (line 153).
  2. **Non-exact `raw_frames` length check:** If a WAV header lies about `n_frames`, `np.frombuffer` raises `ValueError: buffer size must be a multiple of element size` (outside the `try/except` at line 118!).
  3. **Loud continuous wind/fan noise passes `-50 dBFS`:** RMS loudness cannot distinguish human speech from traffic noise—which is why Part B adds a **post-ASR** `no_speech_prob` check!
  4. **Memory spike on huge WAV:** `wf.readframes(n_frames)` loads up to 25 MB raw bytes plus a `float64` copy (`4×` larger = ~100 MB for a 25 MB 16-bit WAV).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why check magic bytes when the upload already has a `.wav` extension?"*
     **A:** File extensions are purely user-controlled strings. Attackers or buggy mobile recorders can upload empty/HTML/corrupt payloads named `voice.wav`; magic bytes validate the container header in 16 bytes before invoking parsers or external ASR APIs.
  2. **Q:** *"Why divide 8-bit WAV samples after subtracting `128.0`, unlike 16-bit WAV?"*
     **A:** The RIFF WAV specification defines 8-bit PCM as unsigned (`0..255` with silence at `128`), while 16-bit and 32-bit PCM are signed two's-complement integers centered at `0`.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Generate a 1-second sine wave at full amplitude (`32767 * np.sin(...)`) clipped at `±32767` and verify `_inspect_wav` returns `AUDIO_CLIPPED`; then test a 0.3s clip for `AUDIO_TOO_SHORT`.
- **Rebuild-From-Scratch Target:** Add 24-bit PCM unpacking (`sampwidth == 3`) and wrap `np.frombuffer` inside a safe byte-length alignment check.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** What does `-50 dBFS` represent physically, and why is `max(rms, 1e-10)` required before `math.log10`?
   <details><summary>Reveal Answer</summary>It's 50 dB below digital full scale (virtually silent). Without clamping away from `0`, digital silence (`rms == 0.0`) causes `math.log10(0.0)` to raise `ValueError: math domain error`.</details>
2. **Code-Trace:** Which bytes must match for a valid `.m4a` magic-byte check?
   <details><summary>Reveal Answer</summary>Bytes `4:8` must equal `b"ftyp"` (`len(header) >= 8`, line 39–40).</details>
3. **Production Failure:** A noisy motorcycle honks continuously at `-15 dBFS` for 3 seconds with zero speech. Does Part A reject it?
   <details><summary>Reveal Answer</summary>No—loud noise passes RMS loudness and non-clipping checks. It is caught in Part B by Groq Whisper's post-ASR `no_speech_prob > 0.85` / empty-transcript gate.</details>

