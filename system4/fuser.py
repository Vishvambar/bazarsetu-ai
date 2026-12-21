"""
BazarSetu V3.0 - System 4 Multimodal Fuser.
Fuses System 2 (ProductIntelligenceOutput) and System 3 (VoiceIntelligenceOutput)
into MultimodalProductRecord with explicit provenance, partial-run support,
and idempotent upgrades that preserve human_confirmed fields.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from config import CONFIG
from core.product_master import resolve_within_base
from system2.schemas import ProductIntelligenceOutput
from system3.schemas import VoiceIntelligenceOutput
from system4.contradiction_detector import detect_contradictions, generate_clarification_mcqs
from system4.schemas import (
    ContradictionCheckStatus,
    ContradictionRecord,
    FusedField,
    FusionMode,
    MultimodalProductRecord,
    ProvenanceSource,
)

logger = logging.getLogger("BazarSetu.System4Fuser")


def _load_system2(meta_dir: Path) -> Optional[ProductIntelligenceOutput]:
    p = resolve_within_base(meta_dir, "system2_intelligence.json")
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    payload = raw.get("result") if isinstance(raw, dict) and "result" in raw else raw
    if payload is None:
        return None
    return ProductIntelligenceOutput.model_validate(payload)


def _load_system3(meta_dir: Path) -> Optional[VoiceIntelligenceOutput]:
    p = resolve_within_base(meta_dir, "system3_voice.json")
    if not p.exists():
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = VoiceIntelligenceOutput.model_validate(raw)
    if out.status != "completed":
        return None
    return out


def _load_existing_system4(meta_dir: Path) -> Optional[MultimodalProductRecord]:
    p = resolve_within_base(meta_dir, "system4_multimodal.json")
    if not p.exists():
        return None
    try:
        return MultimodalProductRecord.model_validate_json(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def fuse_product_modalities(
    product_id: str,
    storage_root: Optional[Path] = None,
) -> MultimodalProductRecord:
    """
    Fuse saved System 2 and/or System 3 outputs for product_id.
    Raises FileNotFoundError if neither System 2 nor System 3 output exists.
    """
    root = Path(storage_root) if storage_root else CONFIG.storage_root
    products_root = root.resolve() / "products"
    product_dir = resolve_within_base(products_root, product_id)
    meta_dir = product_dir / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    s2 = _load_system2(meta_dir)
    s3 = _load_system3(meta_dir)

    if s2 is None and s3 is None:
        raise FileNotFoundError(
            f"Neither System 2 nor valid System 3 output found for product_id='{product_id}'."
        )

    existing = _load_existing_system4(meta_dir)

    if s2 is not None and s3 is not None:
        fusion_mode = FusionMode.FULL_MULTIMODAL
        check_status = ContradictionCheckStatus.EXECUTED
    elif s2 is not None:
        fusion_mode = FusionMode.VISION_ONLY
        check_status = ContradictionCheckStatus.SKIPPED_PARTIAL_INPUT
    else:
        fusion_mode = FusionMode.VOICE_ONLY
        check_status = ContradictionCheckStatus.SKIPPED_PARTIAL_INPUT

    fields: Dict[str, FusedField] = {}

    if s2 is not None:
        fields["product_name"] = FusedField(
            value=s2.product_identity.catalog_title_en,
            provenance=ProvenanceSource.VISUAL_OBSERVATION,
            confidence=s2.audit_telemetry.overall_confidence,
            vision_value=s2.product_identity.catalog_title_en,
        )
        fields["category"] = FusedField(
            value=s2.ondc_taxonomy.category,
            provenance=ProvenanceSource.VISUAL_OBSERVATION,
            confidence=s2.ondc_taxonomy.confidence,
            vision_value=s2.ondc_taxonomy.category,
        )
        fields["domain_code"] = FusedField(
            value=s2.ondc_taxonomy.domain_code.value,
            provenance=ProvenanceSource.VISUAL_OBSERVATION,
            confidence=s2.ondc_taxonomy.confidence,
            vision_value=s2.ondc_taxonomy.domain_code.value,
        )
        fields["primary_color"] = FusedField(
            value=s2.color_profile.primary_color.standard_family,
            provenance=ProvenanceSource.VISUAL_OBSERVATION,
            confidence=s2.audit_telemetry.overall_confidence,
            vision_value=s2.color_profile.primary_color.standard_family,
        )
        fields["materials"] = FusedField(
            value=[m.material_name for m in s2.materials],
            provenance=ProvenanceSource.VISUAL_OBSERVATION,
            confidence=min(m.confidence for m in s2.materials),
            vision_value=[m.material_name for m in s2.materials],
        )
        fields["description_en"] = FusedField(
            value=s2.product_identity.description_en,
            provenance=ProvenanceSource.VISUAL_OBSERVATION,
            confidence=s2.audit_telemetry.overall_confidence,
            vision_value=s2.product_identity.description_en,
        )
        if s2.text_and_seals.certification_seals:
            fields["certification_seals"] = FusedField(
                value=s2.text_and_seals.certification_seals,
                provenance=ProvenanceSource.IMAGE_OCR,
                confidence=s2.text_and_seals.text_legibility_confidence,
                vision_value=s2.text_and_seals.certification_seals,
            )

    if s3 is not None:
        if s3.product_name:
            prev_vis = fields["product_name"].vision_value if "product_name" in fields else None
            # Seller-stated product name takes precedence when present, with provenance
            fields["product_name"] = FusedField(
                value=s3.product_name,
                provenance=ProvenanceSource.SELLER_VOICE,
                confidence=0.85,
                vision_value=prev_vis,
                voice_value=s3.product_name,
            )
        if s3.colors:
            if "primary_color" in fields:
                fields["primary_color"].voice_value = s3.colors[0]
            else:
                fields["primary_color"] = FusedField(
                    value=s3.colors[0],
                    provenance=ProvenanceSource.SELLER_VOICE,
                    confidence=0.80,
                    voice_value=s3.colors[0],
                )
        if s3.materials:
            if "materials" in fields:
                fields["materials"].voice_value = s3.materials
            else:
                fields["materials"] = FusedField(
                    value=s3.materials,
                    provenance=ProvenanceSource.SELLER_VOICE,
                    confidence=0.80,
                    voice_value=s3.materials,
                )
        if s3.dimensions:
            fields["dimensions"] = FusedField(
                value=s3.dimensions,
                provenance=ProvenanceSource.DETERMINISTIC_NORMALIZED,
                confidence=0.90,
                voice_value=s3.dimensions,
            )
        if s3.weight_or_quantity is not None:
            fields["weight_or_quantity"] = FusedField(
                value=s3.weight_or_quantity.model_dump(mode="json"),
                provenance=ProvenanceSource.DETERMINISTIC_NORMALIZED,
                confidence=0.92,
                voice_value=s3.weight_or_quantity.raw_text,
            )
        if s3.production_time_days is not None:
            fields["production_time_days"] = FusedField(
                value=s3.production_time_days,
                provenance=ProvenanceSource.DETERMINISTIC_NORMALIZED,
                confidence=0.90,
                voice_value=s3.production_time_days,
            )
        if s3.seller_cost_inr is not None:
            fields["seller_cost_inr"] = FusedField(
                value=s3.seller_cost_inr,
                provenance=ProvenanceSource.DETERMINISTIC_NORMALIZED,
                confidence=0.95,
                voice_value=s3.seller_cost_inr,
            )

    # Idempotent upgrade: preserve any human_confirmed fields from prior System 4 record
    preserved_audit = list(existing.resolution_audit_log) if existing else []
    confirmed_field_names = set()
    latest_confirmed_pair: Dict[str, tuple] = {}
    if existing:
        for entry in existing.resolution_audit_log:
            latest_confirmed_pair[entry.field] = (entry.previous_vision_value, entry.previous_voice_value)
        for fname, fval in existing.fields.items():
            if fval.provenance == ProvenanceSource.HUMAN_CONFIRMED:
                # Keep human_confirmed value/provenance/confidence, update raw modality refs if newly available
                merged_field = fval.model_copy()
                if fname in fields:
                    if fields[fname].vision_value is not None:
                        merged_field.vision_value = fields[fname].vision_value
                    if fields[fname].voice_value is not None:
                        merged_field.voice_value = fields[fname].voice_value
                fields[fname] = merged_field
                confirmed_field_names.add(fname)

    contradictions: list[ContradictionRecord] = []
    if s2 is not None and s3 is not None:
        raw_conflicts = detect_contradictions(s2, s3)
        for c in raw_conflicts:
            if c.field_name in confirmed_field_names:
                prev_pair = latest_confirmed_pair.get(c.field_name)
                if prev_pair is not None and prev_pair == (c.vision_value, c.voice_value):
                    c.resolved = True
            contradictions.append(c)

    mcqs = generate_clarification_mcqs(fusion_mode, fields, contradictions)
    needs_review = sorted(
        {c.field_name for c in contradictions if not c.resolved}
        | {q.target_field for q in mcqs if q.required}
    )

    record = MultimodalProductRecord(
        product_id=product_id,
        fusion_mode=fusion_mode,
        contradiction_check_status=check_status,
        fields=fields,
        contradictions=contradictions,
        clarification_questions=mcqs,
        needs_seller_review=needs_review,
        resolution_audit_log=preserved_audit,
        updated_at_iso=datetime.now(timezone.utc).isoformat(),
    )

    out_path = resolve_within_base(meta_dir, "system4_multimodal.json")
    tmp_path = out_path.with_name(f".system4_{product_id}.tmp")
    tmp_path.write_text(
        json.dumps(record.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(out_path)
    logger.info(
        "Persisted System 4 multimodal record for %s (mode=%s, conflicts=%d)",
        product_id,
        fusion_mode.value,
        len(contradictions),
    )
    return record

