# Level 4.4 — Provider-Agnostic ASR Layer (`system3/asr_provider.py`)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 4.4 — Provider-Agnostic ASR Layer (system3/asr_provider.py)`
- **Strict Prerequisites:** `L1.1` (`GROQ_API_KEY` env contract)
- **Exact Source Scope:** `system3/asr_provider.py` (**Lines 1–194**) — `ASRUpstreamError`, `ASRTimeoutError`, `ASRResult`, `ASRProvider` (ABC), `_load_env_key`, `GroqWhisperProvider`, `MockASRProvider`.
- **What You Will Own After This Level:**
  1. Explain the **Strategy / Adapter Pattern** (`ASRProvider` ABC) allowing instant swaps between Groq Whisper, local Whisper, Sarvam AI, or `MockASRProvider`.
  2. Trace raw **manual `multipart/form-data` HTTP upload** using Python stdlib `urllib.request` (zero `requests`/`httpx` dependency!).
  3. Understand exception hierarchy (`ASRTimeoutError` subclasses `ASRUpstreamError`) mapping cleanly to HTTP `504` vs `503` in `api/server.py`.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
System 3 shouldn't be welded permanently to one cloud speech-to-text vendor. `asr_provider.py` defines a **universal power socket** (`ASRProvider.transcribe()`):
- Today we plug in **`GroqWhisperProvider`** (`whisper-large-v3-turbo` over HTTPS—very fast on Hindi/Marathi/Hinglish!).
- During offline unit tests we plug in **`MockASRProvider`** (instant deterministic transcript, zero network!).
- Tomorrow we can plug in local `faster-whisper` or another Indic ASR provider without changing a single line of `System3VoiceEngine`.

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **`ABC` + `@abstractmethod`:** Forces every concrete provider to implement `transcribe(...) -> ASRResult`; instantiating `ASRProvider()` directly raises `TypeError`.
- **Exception Subclassing:** `class ASRTimeoutError(ASRUpstreamError):` lets callers catch *specific* timeouts (`504 Gateway Timeout`) first, then general upstream failures (`503 Service Unavailable`).
- **Multipart Form-Data Wire Protocol:** Binary boundary string (`----BazarSetuBoundary<hex>`) separates form fields (`model`, `response_format`, `language`) and raw audio bytes inside a single HTTP POST body. Ending marker requires trailing `--` (`--boundary--\r\n`).
- **`verbose_json` Response Format:** Unlike plain `json` (which only returns `{"text": "..."}`), Whisper `verbose_json` returns `language`, `duration`, and per-segment `avg_logprob` and `no_speech_prob` needed by `L4.3`!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `GroqWhisperProvider(api_key: Optional[str] = None, timeout_seconds: float = 25.0)`
  - Endpoint: `https://api.groq.com/openai/v1/audio/transcriptions`
  - Model: `whisper-large-v3-turbo`
- `MockASRProvider(responses_by_step=None, default_result=None)` — matches `step_label`, then `audio_path.name`, then `default_result`.
- `ASRResult`: `text: str`, `language: Optional[str]`, `duration: Optional[float]`, `avg_logprob: Optional[float]`, `no_speech_prob: Optional[float]`, `raw_response: Dict[str, Any]`.

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Exceptions, Dataclass, ABC & `_load_env_key`
```python
# Lines 22–67
class ASRUpstreamError(RuntimeError): ...
class ASRTimeoutError(ASRUpstreamError): ...

@dataclass
class ASRResult:
    text: str
    language: Optional[str] = None
    duration: Optional[float] = None
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    raw_response: Dict[str, Any] = field(default_factory=dict)

class ASRProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_path: Path, language=None, step_label=None) -> ASRResult: ...

def _load_env_key(key_name: str) -> str:
    val = os.getenv(key_name, "").strip()
    if val: return val
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == key_name:
                    return v.strip().strip('"').strip("'")
        except Exception:
            pass
    return ""
```
- **Lines 51–67:** Pure-stdlib `.env` fallback reader (no `python-dotenv` needed!). Checks process environment first so Docker/Kaggle env vars always win over local `.env`.

#### `GroqWhisperProvider.transcribe()`
```python
# Lines 80–163
    def transcribe(self, audio_path, language=None, step_label=None) -> ASRResult:
        if not self.api_key:
            raise ASRUpstreamError("GROQ_API_KEY is not configured.")
        boundary = f"----BazarSetuBoundary{uuid.uuid4().hex}"
        mime_type = mimetypes.guess_type(str(audio_path))[0] or "application/octet-stream"
        file_bytes = audio_path.read_bytes()
        # builds multipart body with model, response_format=verbose_json, optional language, file
        ...
        req = urllib.request.Request(
            self.ENDPOINT, data=body, method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "BazarSetu/3.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_text = resp.read().decode("utf-8")
        except socket.timeout as exc:
            raise ASRTimeoutError(...) from exc
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise ASRUpstreamError(f"Groq Whisper HTTP {exc.code}: {err_body}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, socket.timeout):
                raise ASRTimeoutError(...) from exc
            raise ASRUpstreamError(...) from exc

        payload = json.loads(raw_text)
        segments = payload.get("segments") or []
        # unweighted mean of avg_logprob and no_speech_prob across segments
        ...
        return ASRResult(text=..., language=..., duration=..., avg_logprob=..., no_speech_prob=..., raw_response=payload)
```
- **Line 127 (`User-Agent: BazarSetu/3.0`):** Important! Cloudflare in front of Groq's API blocks default `Python-urllib/3.x` User-Agent with HTTP 403 error 1010!
- **Lines 130–142:** Notice Python catches `socket.timeout` directly *and* wrapped inside `URLError.reason`—good defensive handling!

#### `MockASRProvider`
```python
# Lines 166–194
class MockASRProvider(ASRProvider):
    def __init__(self, responses_by_step=None, default_result=None):
        self.responses_by_step = responses_by_step or {}
        self.default_result = default_result or ASRResult(
            text="Handmade terracotta diya, red clay, 500 gram, 2 din, 250 rupaye",
            language="hi", duration=2.4, avg_logprob=-0.22, no_speech_prob=0.05,
        )
    def transcribe(self, audio_path, language=None, step_label=None) -> ASRResult:
        if step_label and step_label in self.responses_by_step:
            return self.responses_by_step[step_label]
        if audio_path.name in self.responses_by_step:
            return self.responses_by_step[audio_path.name]
        return self.default_result
```
- Allows per-step or per-filename test fixtures cleanly.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Live Groq Whisper Transcription
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `77` | `_load_env_key("GROQ_API_KEY")` | Key string loaded | Ready for Bearer header |
| 2 | `89–118` | Build multipart POST body | `model=whisper-large-v3-turbo`, `verbose_json`, audio bytes | Zero external HTTP libs |
| 3 | `131` | `urlopen(req, timeout=25.0)` | HTTP 200 JSON | Cloudflare accepts custom `User-Agent` |
| 4 | `145–163` | Average segment probs | `ASRResult(text=..., no_speech_prob=0.04)` | Ready for `check_post_asr_quality` |

#### Failure Path — Missing API Key / Upstream Timeout
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `86–87` | `api_key == ""` | Raises `ASRUpstreamError` | Maps to HTTP `503` |
| 2 | `133–134` | Network stalls `> 25s` | Raises `ASRTimeoutError` | Maps to HTTP `504` |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.1` (env contract — zero internal imports).
- **Who Uses This Brick Next (Forward Pointer Only):** `L4.8` (`system3/engine.py`), `L6.6` (`api/server.py` catches `ASRTimeoutError`/`ASRUpstreamError`), `L6.14` (tests).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Stdlib `urllib.request` vs `groq` SDK / `httpx`:* Avoids extra dependencies and keeps System 3 runnable everywhere, while `GroqWhisperProvider` swaps cleanly behind `ASRProvider`.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **No retry/backoff on transient HTTP `429` / `502` / `503` errors:** A single blip from Groq fails the seller's upload immediately.
  2. **Unweighted segment average (lines 150–155):** A 0.2s noise burst segment counts equally with a 10s speech segment! Duration-weighted average is far more accurate.
  3. **No `json.JSONDecodeError` or `ssl` exception wrapping:** If Groq returns non-JSON (e.g., HTML 502 page without HTTPError), `json.loads` leaks raw `JSONDecodeError` (HTTP 500) instead of `ASRUpstreamError` (HTTP 503).
  4. **Unbounded `file_bytes = audio_path.read_bytes()`:** Assumes caller already ran `check_pre_asr_quality` (`< 25 MB`).
  5. **Minor:** `audio_path.name` inside `Content-Disposition` isn't stripped of quotes/CRLF (safe when coming from `ProductMaster.store_audio`, risky if called directly with untrusted filenames).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why does `GroqWhisperProvider` explicitly send `'User-Agent': 'BazarSetu/3.0'`?"*
     **A:** Many API gateways behind Cloudflare block the default `Python-urllib/3.x` User-Agent signature with HTTP 403. Sending an application-specific User-Agent avoids false bot-filter blocks.
  2. **Q:** *"Why distinguish `ASRTimeoutError` from `ASRUpstreamError` via inheritance?"*
     **A:** Callers like FastAPI can map timeouts specifically to HTTP `504 Gateway Timeout` and other upstream failures to `503 Service Unavailable`, while generic callers catching `ASRUpstreamError` still handle both cleanly.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Instantiate `GroqWhisperProvider(api_key="")` and call `transcribe(Path("dummy.wav"))`—verify `ASRUpstreamError` fires immediately before opening any socket or reading the file!
- **Rebuild-From-Scratch Target:** Wrap `GroqWhisperProvider` with a **2-retry exponential backoff decorator** retrying on `HTTP 429/502/503` and `ASRTimeoutError`, plus duration-weighted segment averaging.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `GroqWhisperProvider` request `response_format="verbose_json"` instead of `"json"`?
   <details><summary>Reveal Answer</summary>`verbose_json` includes `language`, `duration`, and per-segment `avg_logprob` and `no_speech_prob`, which `check_post_asr_quality` uses to reject silent or noisy audio clips.</details>
2. **Code-Trace:** If `MOCK_ASR` is passed `step_label="pricing"` and `audio_path=Path("foo.wav")`, and `responses_by_step` has both `"pricing"` and `"foo.wav"`, which wins?
   <details><summary>Reveal Answer</summary>`"pricing"` (`step_label`) is checked first at line 189, before `audio_path.name` at line 191.</details>
3. **Production Failure:** A caller forgets to pass a `.env` or set `GROQ_API_KEY`. When does `GroqWhisperProvider` fail—at `__init__` or at `transcribe()`?
   <details><summary>Reveal Answer</summary>At `transcribe()` (lines 86–87), allowing `System3VoiceEngine` and FastAPI startup to succeed cleanly even when Groq isn't configured.</details>

