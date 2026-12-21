# Level 3.6 — Visual Search Part A: Duplicate Listing Index (`system2/visual_search.py`, Lines 1–179)

---

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 3.6 — Visual Search Part A: Duplicate Index & Escalation Gate`
- **Strict Prerequisites:** `L1.2` (`CONFIG`), `L1.4` (`resolve_within_base`), `L3.1` (`ProductIntelligenceOutput`), `L3.2` (`SigLIPEncoder`, `l2_normalize`), `L3.3` (`PATCH_SIZE`, `compute_patch_aligned_size`)
- **Exact Source Scope:** `system2/visual_search.py` (**Lines 1–179**) — `DEFAULT_DUPLICATE_THRESHOLD`, `should_escalate_label`, `DuplicateMatch`, `DuplicateSearchResult`, and `VisualDuplicateIndex` (`__init__`, `_load_unlocked`, `_save_unlocked`, `count`, `upsert`, `search_similar`, `index_and_search`).
- **What You Will Own After This Level:**
  1. Trace how **atomic `.tmp` + `replace()` JSON persistence** makes the 768-d embedding index crash-safe (contrast with `product_master.py`!).
  2. Understand the exact **Step 6 escalation gate** (`has_visible_text AND (needs_highres_label_crop OR legibility < 0.75)`).
  3. Spot scalability bottlenecks of a linear-scan JSON vector store (`O(N × D)` + full file rewrite on every `upsert`) and when to migrate to FAISS / pgvector / Qdrant.

---

### Section 2: Plain-English Mental Model (Zero Jargon First)
Small sellers often accidentally photograph and upload the **exact same brass diya twice**. Part A maintains a **photo fingerprint album (`system2_visual_index.json`)**:
- Whenever a new product arrives, SigLIP turns its photo into a 768-number GPS coordinate (`L3.2`).
- Part A compares that coordinate against every saved product in the album (skipping itself!).
- Any existing product with similarity `>= 0.88` gets flagged as a **possible duplicate listing**, before adding the new item to the album.

It also defines the tiny boolean gate (`should_escalate_label`) that decides whether a blurry tag needs a zoomed-in second look (Part B).

---

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **Atomic File Replacement (`tmp.replace(target)`):**
  ```python
  tmp = self.index_path.with_suffix(".tmp")
  tmp.write_text(json.dumps(self._entries), encoding="utf-8")
  tmp.replace(self.index_path)  # atomic POSIX rename!
  ```
  Readers never see a half-written JSON file during a crash or concurrent load.
- **Exact Search vs ANN (Approximate Nearest Neighbor):** Looping over `dict.items()` and calling `np.dot()` is **exact brute-force search** ($O(N \cdot 768)$). For `< 5,000` seller products, NumPy handles it in a few milliseconds; at `100,000+` SKUs, switch to a matrix multiply or FAISS/HNSW/pgvector.
- **Self-Match Exclusion (`if query_product_id and pid == query_product_id: continue`):** Essential when re-analyzing an existing `product_id` (`force=True`) so it doesn't flag itself as a `1.000` duplicate!

---

### Section 4: Exact Inputs, Outputs & Data Shapes
- `DEFAULT_DUPLICATE_THRESHOLD = 0.88`
- `should_escalate_label(output: ProductIntelligenceOutput) -> bool`
- `VisualDuplicateIndex(index_path=None, encoder=None)` — defaults to `CONFIG.storage_root / "system2_visual_index.json"`.
- On-disk JSON format: `{ "<product_id>": { "embedding": [768 floats rounded to 6 decimals], "metadata": {title_en, category, domain_code, ...} } }`.
- `DuplicateSearchResult`: `product_id`, `threshold`, `has_duplicates: bool`, `matches: List[DuplicateMatch]` (sorted descending, capped at `top_k`).

---

### Section 5: Exhaustive Block-by-Block Code Walkthrough

#### Escalation Gate & Dataclasses
```python
# Lines 32–61
DEFAULT_DUPLICATE_THRESHOLD = 0.88

def should_escalate_label(output: ProductIntelligenceOutput) -> bool:
    seals = output.text_and_seals
    return bool(
        seals.has_visible_text
        and (seals.needs_highres_label_crop or float(seals.text_legibility_confidence) < 0.75)
    )

@dataclass
class DuplicateMatch:
    product_id: str
    similarity: float
    title_en: str = ""
    category: str = ""
    domain_code: str = ""
    thumbnail_url: str = ""

@dataclass
class DuplicateSearchResult:
    product_id: str
    threshold: float
    has_duplicates: bool
    matches: List[DuplicateMatch] = field(default_factory=list)
```
- **Lines 35–41:** Strict conjunction: if an item has *no* visible text (plain terracotta pot), escalation **never** fires—saving an entire Gemma 4 pass!

#### `VisualDuplicateIndex` Persistence & Search
```python
# Lines 62–179 (core methods)
class VisualDuplicateIndex:
    def __init__(self, index_path=None, encoder=None):
        self.index_path = Path(index_path) if index_path else (CONFIG.storage_root / "system2_visual_index.json")
        self.encoder = encoder or SigLIPEncoder(lazy_load=True)
        self._lock = threading.Lock()
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._load_unlocked()

    def _save_unlocked(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entries), encoding="utf-8")
        tmp.replace(self.index_path)

    def upsert(self, product_id: str, embedding: np.ndarray, metadata=None) -> None:
        normed = l2_normalize(np.asarray(embedding, dtype=np.float32))
        with self._lock:
            self._entries[product_id] = {
                "embedding": [round(float(x), 6) for x in normed.tolist()],
                "metadata": dict(metadata or {}),
            }
            self._save_unlocked()

    def search_similar(self, query_embedding, query_product_id="", threshold=DEFAULT_DUPLICATE_THRESHOLD, top_k=5):
        query_vec = l2_normalize(np.asarray(query_embedding, dtype=np.float32))
        matches = []
        with self._lock:
            for pid, entry in self._entries.items():
                if query_product_id and pid == query_product_id:
                    continue
                stored = entry.get("embedding")
                if not stored:
                    continue
                vec = l2_normalize(np.asarray(stored, dtype=np.float32))
                if vec.shape != query_vec.shape:
                    continue
                sim = float(np.dot(query_vec, vec))
                if sim >= threshold:
                    meta = entry.get("metadata") or {}
                    matches.append(DuplicateMatch(product_id=pid, similarity=round(sim, 4), ...))
        matches.sort(key=lambda m: m.similarity, reverse=True)
        trimmed = matches[:top_k]
        return DuplicateSearchResult(product_id=query_product_id, threshold=threshold, has_duplicates=len(trimmed) > 0, matches=trimmed)

    def index_and_search(self, product_id, image_source=None, image_embedding=None, metadata=None, threshold=0.88, top_k=5):
        emb = self.encoder.encode_image(image_source) if image_embedding is None else l2_normalize(image_embedding)
        search_res = self.search_similar(query_embedding=emb, query_product_id=product_id, threshold=threshold, top_k=top_k)
        self.upsert(product_id=product_id, embedding=emb, metadata=metadata)
        return search_res, emb
```
- **Lines 107:** Rounds floats to 6 decimal places (shrinks JSON size by ~50% with `< 1e-6` precision loss).
- **Lines 127–135:** Skips self, empty vectors, and mismatched embedding dimensions (protects against model upgrades like 768-d → 1024-d!).
- **Lines 155–179:** Reuses a precomputed `image_embedding` if Step 5 (`TaxonomyGrounder`) already computed it on GPU 0—saving an entire SigLIP forward pass! Searches *before* upserting.

---

### Section 6: Step-by-Step Concrete Dry-Run Trace Table

#### Happy Path — Re-uploading the Same Kalash Under a New ID
| Step | Line(s) | Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `167–172` | `index_and_search("kalash_dup", image_embedding=emb)` | Reuses GPU 0 vector | Zero duplicate SigLIP pass |
| 2 | `134–146` | `np.dot(query_vec, vec)` vs `"kalash_orig"` | `sim = 0.9642 >= 0.88` | Added to `matches` |
| 3 | `178` | `self.upsert("kalash_dup", ...)` | Atomic write via `.tmp` → `.replace()` | Crash-safe update |

#### Edge / Failure Path — Corrupt JSON & Escalation Gate
| Step | Line(s) | Expression | Value / State | Why |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `83–86` | `_load_unlocked()` on corrupt JSON | Logs warning, resets `self._entries = {}` | Next `upsert` overwrites the corrupt file! |
| 2 | `37–41` | `has_visible_text=False, text_legibility_confidence=0.2` | `should_escalate_label -> False` | Conjunction skips unnecessary escalation |

---

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** `L1.2` (`CONFIG`), `L1.4` (`resolve_within_base`), `L3.1`, `L3.2` (`SigLIPEncoder`, `l2_normalize`), `L3.3` (`PATCH_SIZE`, `compute_patch_aligned_size`).
- **Who Uses This Brick Next (Forward Pointer Only):** `L3.7` (`visual_search.py` Part B), `L6.2` & `L6.5` (`api/server.py`).

---

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why This Design (and What Was Rejected):**
  - *Flat JSON + NumPy vs Qdrant/FAISS:* Zero extra infra daemon inside a Kaggle notebook. Clean boundary makes swapping `VisualDuplicateIndex` for `faiss.IndexFlatIP` or Postgres `pgvector` a drop-in change.
- **Brutally Honest Code Audit (Real Flaws in Current Code):**
  1. **Re-normalizes and parses JSON list → NumPy array on every query loop (line 131):** For 10,000 products, `np.asarray` runs 10,000 times per request! Keeping a cached `(N, 768) float32` matrix makes it 100× faster (`mat @ query_vec`).
  2. **Silent data loss on corrupt JSON (lines 83–86):** If the index file is temporarily unreadable, `_entries` resets to `{}`, and the *very next* `upsert()` wipes all previously indexed products!
  3. **Full JSON rewrite on every `upsert`:** $O(N)$ disk write per product; won't scale past a few thousand items (and `with_suffix(".tmp")` could collide across two separate processes—use `tempfile.NamedTemporaryFile` in the same dir!).
  4. **Duplicate search compares across ALL sellers globally** (no `seller_id` scoping—so two artisans selling similar-looking brass diyas trigger false duplicates!).
  5. **Unused imports:** `asdict` (line 16), `PATCH_SIZE` (line 27 — used nowhere in `visual_search.py`).
- **2 Real MNC Interview Questions & Strong Answers:**
  1. **Q:** *"Why is `index_path.with_suffix('.tmp')` + `tmp.replace()` safer than `write_text()` directly, and when does it still break?"*
     **A:** On POSIX, `replace()` (atomic `rename`) prevents truncated/partial JSON reads on crash. It breaks with **multi-process workers** (e.g., `uvicorn --workers 4`) because two processes collide on the same `.tmp` filename and overwrite each other's in-memory `_entries` dict. Fix: SQLite/pgvector or file-locked unique temp files.
  2. **Q:** *"How would you evolve `VisualDuplicateIndex` from 500 SKUs to 500,000 SKUs?"*
     **A:** Move embeddings out of JSON into a vector store (`pgvector` HNSW or `FAISS`/`Qdrant`), filter by `seller_id` + `domain_code` metadata *before* ANN search, and store float32/int8 quantized vectors (`500k × 768 × 4 bytes ≈ 1.5 GB`).

---

### Section 9: Hands-On Break-It & Rebuild-It Lab (For Saturday Practice)
- **Break-It Experiment:** Write `"{bad json"` into a temp `idx.json`, open `VisualDuplicateIndex(index_path=tmp_idx)`, and call `upsert("p1", np.ones(768))`. Confirm the warning fires and `idx.json` is cleanly overwritten with only `"p1"`.
- **Rebuild-From-Scratch Target:** Rewrite `VisualDuplicateIndex` backed by SQLite (or a cached `(N, 768)` NumPy matrix + `seller_id` filter) keeping the exact same `upsert` / `search_similar` interface.

---

### Section 10: Mastery Check (Do Not Advance Until You Pass)
1. **Conceptual:** Why does `index_and_search` accept an optional `image_embedding` parameter?
   <details><summary>Reveal Answer</summary>So `api/server.py` can reuse the exact 768-d vector that `TaxonomyGrounder` already computed on GPU 0 milliseconds earlier, avoiding a redundant SigLIP forward pass.</details>
2. **Code-Trace:** If `query_product_id="p_1"` is already indexed with cosine similarity `1.0` to itself, does `search_similar()` return `"p_1"` in `matches`?
   <details><summary>Reveal Answer</summary>No—line 126 skips `pid == query_product_id` whenever `query_product_id` is non-empty.</details>
3. **Production Failure:** Two separate `uvicorn` worker processes share `storage/system2_visual_index.json` and call `upsert()` concurrently. What happens?
   <details><summary>Reveal Answer</summary>Lost updates and potential `.tmp` file race (`FileNotFoundError` on `replace()`): each worker only holds its own stale in-memory `_entries` dict and writes to the same `.tmp` path.</details>

