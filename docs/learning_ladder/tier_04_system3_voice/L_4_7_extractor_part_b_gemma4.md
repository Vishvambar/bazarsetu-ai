# Level 4.7 — Voice Extractor Part B: `Gemma4VoiceExtractor` (`system3/extractor.py`, Lines 206–282)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 4.7 — Voice Extractor Part B: Gemma 4 Text Extractor`
- **Strict Prerequisites:** `L3.5` (`System2Engine`), `L4.6` (`VoiceExtractor`, `RuleBasedVoiceExtractor`, `compute_missing_fields`)
- **Exact Source Scope:** `system3/extractor.py` (**Lines 206–282**) — `Gemma4VoiceExtractor` (`__init__`, `is_llm_ready`, `extract`).
- **What You Will Own After This Level:**
  1. Explain how System 3 **opportunistically reuses System 2's already-loaded GPU 1 Gemma 4 model** (text-only prompt, zero extra VRAM!) with zero-crash fallback to `RuleBasedVoiceExtractor`.
  2. Understand the `is_llm_ready` property check that tells `api/server.py` whether to acquire the GPU 1 `asyncio.Lock`!
  3. Spot real bugs (`_system2_engine._llm` private attribute access bypassing `System2Engine._lock`, unguarded `float(...)` cast on strings like `"2 days"`).

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Running a whole separate LLM just to read short voice transcripts would waste 8 GB of GPU VRAM we don't have! Instead, Part B is a **smart hitchhiker**:
- *If* Gemma 4 is already warmed up and sitting on GPU 1 for System 2, Part B sends it a tiny text-only note (no images → super fast!) to pull clean structured attributes out of natural Marathi/Hindi/Hinglish speech.
- *If* Gemma 4 isn't loaded—or hiccups with bad JSON—Part B seamlessly hands the transcript to the pocket phrasebook (`RuleBasedVoiceExtractor` from `L4.6`).

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Private-Attribute Duck Typing (`getattr(engine, "_llm", None) is not None`):** Checks readiness without importing `llama_cpp` or `system2` at module load time (preventing circular imports and keeping `system3` lightweight!).
- **Graceful Fallback Pattern:** Wrapping LLM inference in `try/except Exception` and delegating to a deterministic baseline guarantees high availability—a voice listing never 500s just because the LLM emitted malformed text.

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `Gemma4VoiceExtractor(system2_engine: Any = None, fallback: Optional[VoiceExtractor] = None)`
- `@property is_llm_ready -> bool`
- `extract(product_id, transcript, step_transcripts, detected_language=None) -> VoiceIntelligenceOutput` (`extractor_used` is `"gemma4_text"` on success, `"rule_based"` on fallback).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

```python
# Lines 206–282
class Gemma4VoiceExtractor(VoiceExtractor):
    name = "gemma4_text"

    def __init__(self, system2_engine: Any = None, fallback: Optional[VoiceExtractor] = None):
        self._system2_engine = system2_engine
        self._fallback = fallback or RuleBasedVoiceExtractor()

    @property
    def is_llm_ready(self) -> bool:
        return bool(
            self._system2_engine is not None
            and getattr(self._system2_engine, "_llm", None) is not None
        )

    def extract(self, product_id, transcript, step_transcripts, detected_language=None):
        if not self.is_llm_ready or not transcript.strip():
            return self._fallback.extract(product_id, transcript, step_transcripts, detected_language)

        prompt = (
            "Extract artisan product attributes from this Hindi/Marathi/English voice transcript. "
            "Reply ONLY with compact JSON: "
            '{"product_name": str|null, "materials": [str], "colors": [str], '
            '"dimensions": str|null, "production_time_days": float|null, "seller_cost_inr": float|null}.\n'
            f"Step transcripts: {json.dumps(step_transcripts, ensure_ascii=False)}\n"
            f"Full transcript: {transcript}"
        )
        try:
            resp = self._system2_engine._llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1, max_tokens=220,
            )
            content = resp["choices"][0]["message"]["content"]
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if not match:
                raise ValueError("No JSON object in Gemma 4 voice extraction response")
            data = json.loads(match.group(0))
            out = VoiceIntelligenceOutput(
                product_id=product_id, status="completed", quality_code="OK",
                seller_message="Voice description processed.", quality_gate_mode="pending",
                extractor_used=self.name, detected_language=detected_language,
                transcript=transcript, product_name=data.get("product_name"),
                materials=[str(m) for m in (data.get("materials") or []) if m],
                colors=[str(c) for c in (data.get("colors") or []) if c],
                dimensions=data.get("dimensions"),
                production_time_days=float(data["production_time_days"]) if data.get("production_time_days") is not None else None,
                seller_cost_inr=float(data["seller_cost_inr"]) if data.get("seller_cost_inr") is not None else None,
            )
            out.missing_fields = compute_missing_fields(out)
            return out
        except Exception as exc:
            logger.warning("Gemma4VoiceExtractor failed, falling back to RuleBasedVoiceExtractor: %s", exc)
            return self._fallback.extract(product_id, transcript, step_transcripts, detected_language)
```
- **Lines 235–236:** `ensure_ascii=False` preserves Devanagari script verbatim inside the prompt instead of turning it into bloated `\u0915\u093f...` escapes (saving tokens and helping Gemma read Hindi/Marathi natively!).

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — GPU 1 Ready, Clean Hinglish Transcript
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `216–220` | `is_llm_ready` | `True` | `system2_engine._llm` loaded |
| 2 | `239–243` | `_llm.create_chat_completion(...)` | JSON string | Text-only, `max_tokens=220` |
| 3 | `245–271` | Regex `{.*}` + `json.loads` | `extractor_used="gemma4_text"` | Structured fields populated |

#### Failure / Fallback Path — Cold Start (`_llm is None`) or Bad Float
| Step | Line(s) | Expression | Value | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `229` | `is_llm_ready == False` | Delegates to `RuleBasedVoiceExtractor` | Zero crash when System 2 hasn't loaded |
| 2 | `266` | `data["production_time_days"] = "2 days"` | `ValueError` → caught at line 273 → fallback! | `float("2 days")` fails, silently falls back to rules |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L3.5` (duck-typed `System2Engine`), `L4.6` (`VoiceExtractor`, `RuleBasedVoiceExtractor`, `compute_missing_fields`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L4.8` (`system3/engine.py`), `L6.2` & `L6.6` (`api/server.py` checks `extractor.is_llm_ready` to acquire `gpu1_lock`!).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Reusing Gemma 4 on GPU 1 vs external LLM API (GPT-4o-mini / Groq Llama):* Keeps transcript parsing private, free, and local on the Kaggle box with zero extra API latency—while falling back deterministically when GPU 1 isn't loaded.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Bypasses `System2Engine._lock`!** Line 239 reaches straight into private `self._system2_engine._llm.create_chat_completion(...)` without acquiring `self._system2_engine._lock`! Only safe when called *through* FastAPI's `gpu1_lock`—unsafe if called directly from multi-threaded code!
  2. **Stale reference trap in `api/server.py` (foreshadowing `L6.2`):** `get_system3_engine()` passes the *current* global `system2_engine` value at init time—if System 3 initializes *before* System 2 is created, `self._system2_engine` stays permanently `None` even after System 2 loads later!
  3. **No `enable_thinking=False` kwarg passed** on line 239 (could waste tokens thinking!).
  4. **Greedy regex `r"\{.*\}"` (line 245)** spans across extra braces if Gemma outputs commentary with `{}`.
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is `ensure_ascii=False` important in `json.dumps(step_transcripts)` for Hindi/Marathi prompts?"*
     **A:** Default `ensure_ascii=True` turns every Devanagari character into a 6-byte `\uXXXX` escape, exploding token count by ~4–6× and hurting the LLM's native subword tokenization on Indic scripts.
  2. **Q:** *"Why is accessing `self._system2_engine._llm` directly a concurrency smell?"*
     **A:** It breaks encapsulation and bypasses `System2Engine`'s internal `threading.Lock()`. Exposing a public `complete_text(messages, ...)` method on `System2Engine` guarantees every caller respects the mutex automatically.

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Inject a dummy object whose `_llm.create_chat_completion` returns `'{"product_name":"Diya","production_time_days":"2 days"}'` into `Gemma4VoiceExtractor`—verify it catches `ValueError` and returns `extractor_used="rule_based"`.
- **Rebuild-From-Scratch Target:** Add a clean `generate_json_text()` method concept to decouple `Gemma4VoiceExtractor` from private `_llm`, with `safe_float()` helper so `"2 days"` doesn't throw away the rest of Gemma's extracted fields.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `Gemma4VoiceExtractor` expose an `is_llm_ready` property?
   <details><summary>Reveal Answer</summary>FastAPI (`api/server.py`) checks `is_llm_ready` so it only queues onto the single-threaded GPU 1 executor & `gpu1_lock` when Gemma 4 is actually loaded; otherwise extraction runs on the normal thread pool.</details>
2. **Code-Trace:** If `transcript=""` even when `is_llm_ready=True`, does `Gemma4VoiceExtractor` call the LLM?
   <details><summary>Reveal Answer</summary>No—line 229 checks `or not transcript.strip()` and returns via `self._fallback` immediately.</details>
3. **Production Failure:** A standalone Python script calls `Gemma4VoiceExtractor(engine).extract(...)` on Thread A while `engine.predict(...)` runs on Thread B. What happens?
   <details><summary>Reveal Answer</summary>Data race / segfault risk on `llama_cpp.Llama`, because line 239 calls `engine._llm.create_chat_completion()` directly without acquiring `engine._lock`.</details>

