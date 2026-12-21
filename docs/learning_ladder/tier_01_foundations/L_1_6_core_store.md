# Level 1.6 — Durable SQLite Store (`core/store.py`)

### Section 1: Level Header & Prerequisite Gate
- **Level ID & Title:** `Level 1.6 — Durable SQLite Store (WAL Mode)`
- **Strict Prerequisites:** `L1.1`, `L1.2`
- **Exact Source Scope:** `core/store.py` (Lines 1–271) — `SCHEMA_SQL`, `DurableStore` (`__init__`, `close`, `upsert_job`, `get_job`, `upsert_draft`, `get_draft`, `upsert_listing`, `get_listing`, `list_listings`, `delete_listing`, `record_approval`, `record_event`, `list_events`)
- **What You Will Own After This Level:**
  - Explain how `DurableStore` guarantees crash-safe, idempotent persistence for jobs, drafts, listings, approvals, and observability events using only Python's standard library (`sqlite3` + `threading.Lock`).
  - Trace SQLite `ON CONFLICT(...) DO UPDATE` upserts and WAL mode concurrency behavior.
  - Spot real concurrency/scale limits and migration gaps in the current schema.

### Section 2: Plain-English Mental Model (Zero Jargon First)
Imagine a kirana shopkeeper writing orders on loose sticky notes (`JOBS_DB` dict in RAM). If the power blinks, every order disappears; if a clerk writes the same order twice during a retry, the shop ships two bags of rice. `DurableStore` replaces the sticky notes with a **hard-bound ledger book** (`bazarsetu.db`) with numbered lines and a single pen lock—even if the server restarts mid-day, every job, draft, seller approval, and saved listing is still there, and retrying the same listing ID updates the existing row instead of duplicating it.

*What breaks without it:* Restarts wipe all in-flight jobs, drafts, listings, approvals, and latency telemetry.

### Section 3: Concept, Python & ML/Backend Primer (First Principles)
- **SQLite WAL Mode (`PRAGMA journal_mode=WAL;`):** Write-Ahead Logging writes changes to a separate `-wal` file so readers do not block writers and partial crashes remain atomic.
- **`check_same_thread=False` + `threading.Lock`:** Python's `sqlite3` connection forbids cross-thread calls by default. Because FastAPI dispatches sync handlers and `run_in_executor` tasks across worker threads, `DurableStore` shares one connection guarded explicitly by `self._lock`.
- **Idempotent Upsert (`INSERT ... ON CONFLICT(pk) DO UPDATE SET ...`):** Makes retries safe—calling `upsert_listing("demo_saree_01", ...)` twice leaves exactly **1 row**, not 2.
- **`sqlite3.Row`:** Lets you read columns by name (`row["draft_json"]`) and convert rows cleanly via `dict(r)`.

### Section 4: Exact Inputs, Outputs & Data Shapes
- **Constructor Input:** `db_path: Path` (e.g., `CONFIG.storage_root / "bazarsetu.db"`). Creates parent directory and initializes 5 tables if missing.
- **Tables Created:**
  - `jobs(job_id PK, system, product_id, seller_id, status, payload_json, created_at_iso, updated_at_iso)`
  - `drafts(product_id PK, seller_id, draft_version, status, draft_json, updated_at_iso)`
  - `listings(catalog_id PK, seller_id, status, external_marketplace_status, listing_json, updated_at_iso)`
  - `approvals(id AI PK, product_id, asset_id, seller_id, approval_status, feedback_note, created_at_iso)`
  - `observability_events(id AI PK, product_id, system, model_name, model_version, config_version, status, latency_ms, retry_count, cost_inr, detail_json, created_at_iso)`
- **Outputs:** Decoded Python `dict` / `List[Dict[str, Any]]` (or `None` when not found; `bool` from `delete_listing`).

### Section 5: Exhaustive Block-by-Block Code Walkthrough
- **Lines 1–75 (`SCHEMA_SQL`):** Defines the 5 tables idempotently (`CREATE TABLE IF NOT EXISTS`). `jobs`, `drafts`, and `listings` enforce uniqueness via `PRIMARY KEY`, giving free idempotency on retry. `listings` defaults `external_marketplace_status` to `'NOT_SUBMITTED'` so honest status is built into the schema itself. `approvals` and `observability_events` are append-only audit logs (`AUTOINCREMENT`).
- **Lines 78–92 (`DurableStore.__init__` / `close`):** Ensures parent dirs exist, opens SQLite with `check_same_thread=False`, enables `PRAGMA journal_mode=WAL;`, and executes `SCHEMA_SQL` under `self._lock`.
- **Lines 94–121 (`upsert_job` / `get_job`):** Serializes `payload` with `json.dumps(payload, default=str)` so `Path`/datetime/enum-like values don't crash persistence. Updates `status`, `payload_json`, and `updated_at_iso` on conflict while preserving the original `created_at_iso`.
- **Lines 123–145 (`upsert_draft` / `get_draft`):** Stores versioned `CatalogueDraft` snapshots keyed by `product_id`. On conflict, updates `seller_id`, `draft_version`, `status`, `draft_json`, and `updated_at_iso`.
- **Lines 147–196 (`upsert_listing`, `get_listing`, `list_listings`, `delete_listing`):** Parameterizes dynamic `WHERE` clauses (`clauses` + `params`) to prevent SQL injection when filtering by `status` and/or `seller_id`. Orders `list_listings` newest-first (`ORDER BY updated_at_iso DESC`). `delete_listing` returns `cur.rowcount > 0`.
- **Lines 198–218 (`record_approval`):** Appends an immutable seller decision row (`product_id`, `asset_id`, `seller_id`, `approval_status`, `feedback_note`, timestamp).
- **Lines 220–271 (`record_event` / `list_events`):** Records inference telemetry (`system`, `model_name`, `model_version`, `config_version`, `status`, `latency_ms`, `retry_count`, optional known `cost_inr`, optional `detail_json`). `list_events` returns most recent `limit` rows optionally filtered by `product_id`.

### Section 6: Step-by-Step Concrete Dry-Run Trace Table
| Step | Line(s) | Function / Expression | Exact State After Step | Why This Happened |
|---|---|---|---|---|
| 1 | 80–91 | `DurableStore(tmp / "bazarsetu.db")` | WAL enabled; 5 tables created | Safe cold start with zero external DB server |
| 2 | 147–169 | `upsert_listing("demo_saree_01", "seller_a", "LOCAL_LISTING_SAVED", {...})` | 1 row in `listings` (`external_marketplace_status='NOT_SUBMITTED'`) | First local save |
| 3 | 147–169 | Retry same `upsert_listing("demo_saree_01", ...)` | **Still 1 row**; `updated_at_iso` refreshed | `ON CONFLICT(catalog_id) DO UPDATE` makes retry idempotent |
| 4 | 93 + 80 | `close()` then `DurableStore(db_path)` | Reopens same file cleanly | Simulates process restart |
| 5 | 176–190 | `list_listings(seller_id="seller_a")` | Returns `[{"catalog_id": "demo_saree_01", ...}]` | Data survived restart, scoped to `seller_a` |
| 6 (Edge) | 176–190 | `list_listings(seller_id="seller_b")` | Returns `[]` | Parameterized `WHERE seller_id = ?` isolates tenants |

### Section 7: Dependency & Connection Map
- **Bricks Used From Earlier Levels:** None (pure Python stdlib — `json`, `sqlite3`, `threading`, `datetime`, `pathlib`).
- **Who Uses This Brick Next:** `api/server.py` (`L6.2`, `L6.3`, `L6.4`, `L6.6b`) and `eval/test_phase1_phase2_phase3.py` (`L6.14b`).

### Section 8: Engineering Decisions, Trade-Offs & Real Code Audit (MNC Interview Prep)
- **Why SQLite WAL vs Postgres/Redis?** Zero-ops, crash-safe single-file durability suitable for a single FastAPI node and Kaggle pilot without adding infra complexity before traffic justifies it.
- **Brutally Honest Code Audit:**
  1. Single shared `threading.Lock` serializes all writes and reads (`lines 85–271`) — fine for pilot concurrency, bottleneck under heavy multi-core write traffic.
  2. No schema migration version table (`PRAGMA user_version`) yet — adding new columns later will require an explicit `ALTER TABLE` migration step.
  3. `jobs` (`line 23`) and `listings` (`line 43`) store blobs as `payload_json`/`listing_json`, limiting SQL indexing to top-level columns.
- **2 MNC Interview Questions & Strong Answers:**
  - *Q1: Why use `ON CONFLICT DO UPDATE` instead of checking `if not get_listing()` then inserting?* **A:** Check-then-insert has a TOCTOU race condition under concurrent retries; SQLite's `ON CONFLICT` makes the check-and-write atomic inside one transaction.
  - *Q2: Why set `check_same_thread=False` AND still hold a `threading.Lock`?* **A:** `check_same_thread=False` only disables Python's thread-identity guard; it does NOT make the C-level SQLite connection handle thread-safe. The lock prevents interleaved statements/commits corrupting transaction boundaries.

### Section 9: Hands-On Break-It & Rebuild-It Lab
- **Break-It Experiment:** Temporarily remove `ON CONFLICT(catalog_id) DO UPDATE` from `upsert_listing`, run the duplicate save test in `test_phase1_phase2_phase3.py`, and observe `sqlite3.IntegrityError: UNIQUE constraint failed: listings.catalog_id`.
- **Rebuild-From-Scratch Target:** `upsert_listing` + `list_listings` (`lines 147–190`).

### Section 10: Mastery Check
1. Why is `external_marketplace_status` defaulted to `'NOT_SUBMITTED'` at the SQL level?
   <details><summary>Reveal Answer</summary>So even a caller that omits the field can never accidentally store an ambiguous or fake marketplace confirmation state.</details>
2. What happens if `payload` passed to `upsert_job` contains a `pathlib.Path` object?
   <details><summary>Reveal Answer</summary>`json.dumps(payload, default=str)` converts it safely to a string instead of raising `TypeError: Object of type Path is not JSON serializable`.</details>
3. How could `list_listings(seller_id="a' OR '1'='1")` behave?
   <details><summary>Reveal Answer</summary>It safely returns `[]` because `?` placeholders bind values as data, never interpolated SQL syntax.</details>

