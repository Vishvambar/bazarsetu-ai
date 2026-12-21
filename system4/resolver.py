"""
BazarSetu V3.0 - System 4 Conflict & Missing Field Resolver.
Updates ONLY system4_multimodal.json, keeping system2_intelligence.json
and system3_voice.json strictly immutable.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from config import CONFIG
from core.product_master import resolve_within_base
from system4.contradiction_detector import generate_clarification_mcqs
from system4.schemas import (
    FusedField,
    MultimodalProductRecord,
    ProvenanceSource,
    ResolutionAuditEntry,
)

logger = logging.getLogger("BazarSetu.System4Resolver")


_ALLOWED_TARGET_FIELDS = frozenset({
    "product_name",
    "category",
    "domain_code",
    "primary_color",
    "materials",
    "description_en",
    "certification_seals",
    "dimensions",
    "weight_or_quantity",
    "production_time_days",
    "seller_cost_inr",
})


def resolve_multimodal_record(
    product_id: str,
    answers: Dict[str, Any],
    storage_root: Optional[Path] = None,
) -> MultimodalProductRecord:
    """
    Apply seller conflict resolutions / answers onto system4_multimodal.json.
    Marks resolved fields as provenance='human_confirmed', confidence=1.0,
    and appends each change to resolution_audit_log.
    """
    root = Path(storage_root) if storage_root else CONFIG.storage_root
    products_root = root.resolve() / "products"
    product_dir = resolve_within_base(products_root, product_id)
    meta_dir = product_dir / "metadata"
    s4_path = resolve_within_base(meta_dir, "system4_multimodal.json")

    if not s4_path.exists():
        raise FileNotFoundError(
            f"System 4 multimodal record not found for product_id='{product_id}'. Run /fuse first."
        )

    record = MultimodalProductRecord.model_validate_json(s4_path.read_text(encoding="utf-8"))
    now_iso = datetime.now(timezone.utc).isoformat()

    # Map question_id -> target_field from active clarification_questions
    qid_to_field = {q.question_id: q.target_field for q in record.clarification_questions}
    conflict_by_field = {c.field_name: c for c in record.contradictions}

    for key, val in answers.items():
        if val is None or (isinstance(val, str) and not val.strip()):
            continue

        target_field = qid_to_field.get(key, key)
        if target_field not in _ALLOWED_TARGET_FIELDS:
            raise ValueError(f"Unsupported resolution field: {target_field!r}")
        existing_field = record.fields.get(target_field)
        conflict = conflict_by_field.get(target_field)

        prev_vis = (
            conflict.vision_value
            if conflict is not None
            else (existing_field.vision_value if existing_field else None)
        )
        prev_voice = (
            conflict.voice_value
            if conflict is not None
            else (existing_field.voice_value if existing_field else None)
        )

        record.fields[target_field] = FusedField(
            value=val,
            provenance=ProvenanceSource.HUMAN_CONFIRMED,
            confidence=1.0,
            vision_value=prev_vis,
            voice_value=prev_voice,
        )

        if conflict is not None:
            conflict.resolved = True

        record.resolution_audit_log.append(
            ResolutionAuditEntry(
                field=target_field,
                previous_vision_value=prev_vis,
                previous_voice_value=prev_voice,
                confirmed_value=val,
                resolved_at_iso=now_iso,
            )
        )

    record.clarification_questions = generate_clarification_mcqs(
        record.fusion_mode,
        record.fields,
        record.contradictions,
    )
    record.needs_seller_review = sorted(
        {c.field_name for c in record.contradictions if not c.resolved}
        | {q.target_field for q in record.clarification_questions if q.required}
    )
    record.updated_at_iso = now_iso

    tmp_path = s4_path.with_name(f".system4_resolve_{product_id}.tmp")
    tmp_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(s4_path)
    logger.info("Resolved System 4 conflicts for %s (%d answers applied)", product_id, len(answers))
    return record

