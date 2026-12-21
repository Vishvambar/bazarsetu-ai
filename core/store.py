"""
BazarSetu V3.0 - Minimal Durable SQLite Store (Phase 3.8).

Stdlib-only durable persistence for:
  - Processing jobs (System 1 & System 2)
  - Editable catalogue drafts (versioned, seller-scoped)
  - Approved local listings (idempotent upsert, never duplicates on retry)
  - Seller approval audit events
  - Observability events (model/config version, latency, status, retry count, optional known cost)
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    system TEXT NOT NULL,
    product_id TEXT NOT NULL,
    seller_id TEXT NOT NULL DEFAULT 'default_seller',
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at_iso TEXT NOT NULL,
    updated_at_iso TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drafts (
    product_id TEXT PRIMARY KEY,
    seller_id TEXT NOT NULL,
    draft_version INTEGER NOT NULL,
    status TEXT NOT NULL,
    draft_json TEXT NOT NULL,
    updated_at_iso TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS listings (
    catalog_id TEXT PRIMARY KEY,
    seller_id TEXT NOT NULL,
    status TEXT NOT NULL,
    external_marketplace_status TEXT NOT NULL DEFAULT 'NOT_SUBMITTED',
    listing_json TEXT NOT NULL,
    updated_at_iso TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id TEXT NOT NULL,
    asset_id TEXT,
    seller_id TEXT NOT NULL,
    approval_status TEXT NOT NULL,
    feedback_note TEXT,
    created_at_iso TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observability_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id TEXT,
    system TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    config_version TEXT NOT NULL DEFAULT 'v3.1',
    status TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    cost_inr REAL,
    detail_json TEXT,
    created_at_iso TEXT NOT NULL
);
"""


class DurableStore:
    """Thread-safe SQLite store with WAL mode for crash-safe local persistence."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_job(
        self,
        job_id: str,
        system: str,
        product_id: str,
        status: str,
        payload: Dict[str, Any],
        seller_id: str = "default_seller",
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        created_iso = str(payload.get("created_at_iso") or now_iso)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (job_id, system, product_id, seller_id, status, payload_json, created_at_iso, updated_at_iso)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status=excluded.status,
                    payload_json=excluded.payload_json,
                    updated_at_iso=excluded.updated_at_iso
                """,
                (job_id, system, product_id, seller_id, status, json.dumps(payload, default=str), created_iso, now_iso),
            )
            self._conn.commit()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def upsert_draft(self, product_id: str, seller_id: str, draft_version: int, status: str, draft: Dict[str, Any]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO drafts (product_id, seller_id, draft_version, status, draft_json, updated_at_iso)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                    seller_id=excluded.seller_id,
                    draft_version=excluded.draft_version,
                    status=excluded.status,
                    draft_json=excluded.draft_json,
                    updated_at_iso=excluded.updated_at_iso
                """,
                (product_id, seller_id, draft_version, status, json.dumps(draft, default=str), now_iso),
            )
            self._conn.commit()

    def get_draft(self, product_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT draft_json FROM drafts WHERE product_id = ?", (product_id,)).fetchone()
        return json.loads(row["draft_json"]) if row else None

    def upsert_listing(
        self,
        catalog_id: str,
        seller_id: str,
        status: str,
        listing: Dict[str, Any],
        external_marketplace_status: str = "NOT_SUBMITTED",
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO listings (catalog_id, seller_id, status, external_marketplace_status, listing_json, updated_at_iso)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(catalog_id) DO UPDATE SET
                    seller_id=excluded.seller_id,
                    status=excluded.status,
                    external_marketplace_status=excluded.external_marketplace_status,
                    listing_json=excluded.listing_json,
                    updated_at_iso=excluded.updated_at_iso
                """,
                (catalog_id, seller_id, status, external_marketplace_status, json.dumps(listing, default=str), now_iso),
            )
            self._conn.commit()

    def get_listing(self, catalog_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT listing_json FROM listings WHERE catalog_id = ?", (catalog_id,)).fetchone()
        return json.loads(row["listing_json"]) if row else None

    def list_listings(self, status: Optional[str] = None, seller_id: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if seller_id:
            clauses.append("seller_id = ?")
            params.append(seller_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT listing_json FROM listings {where} ORDER BY updated_at_iso DESC",
                params,
            ).fetchall()
        return [json.loads(r["listing_json"]) for r in rows]

    def delete_listing(self, catalog_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM listings WHERE catalog_id = ?", (catalog_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def record_approval(
        self,
        product_id: str,
        seller_id: str,
        approval_status: str,
        asset_id: Optional[str] = None,
        feedback_note: Optional[str] = None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO approvals (product_id, asset_id, seller_id, approval_status, feedback_note, created_at_iso)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (product_id, asset_id, seller_id, approval_status, feedback_note, now_iso),
            )
            self._conn.commit()

    def record_event(
        self,
        system: str,
        model_name: str,
        model_version: str,
        status: str,
        latency_ms: float,
        product_id: Optional[str] = None,
        config_version: str = "v3.1",
        retry_count: int = 0,
        cost_inr: Optional[float] = None,
        detail: Optional[Dict[str, Any]] = None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO observability_events
                (product_id, system, model_name, model_version, config_version, status, latency_ms, retry_count, cost_inr, detail_json, created_at_iso)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    product_id,
                    system,
                    model_name,
                    model_version,
                    config_version,
                    status,
                    float(latency_ms),
                    int(retry_count),
                    cost_inr,
                    json.dumps(detail, default=str) if detail is not None else None,
                    now_iso,
                ),
            )
            self._conn.commit()

    def list_events(self, product_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            if product_id:
                rows = self._conn.execute(
                    "SELECT * FROM observability_events WHERE product_id = ? ORDER BY id DESC LIMIT ?",
                    (product_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM observability_events ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

