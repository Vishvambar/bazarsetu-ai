"""
BazarSetu V3.0 - System 4 Multimodal Fusion & Contradiction Schemas (Pydantic v2).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from system2.schemas import ProductMCQ


class ProvenanceSource(str, Enum):
    SELLER_VOICE = "seller_voice"
    VISUAL_OBSERVATION = "visual_observation"
    IMAGE_OCR = "image_ocr"
    DETERMINISTIC_NORMALIZED = "deterministic_normalized"
    HUMAN_CONFIRMED = "human_confirmed"


class FusionMode(str, Enum):
    FULL_MULTIMODAL = "full_multimodal"
    VISION_ONLY = "vision_only"
    VOICE_ONLY = "voice_only"


class ContradictionCheckStatus(str, Enum):
    EXECUTED = "executed"
    SKIPPED_PARTIAL_INPUT = "skipped_partial_input"


class FusedField(BaseModel):
    value: Any
    provenance: ProvenanceSource
    confidence: float = Field(..., ge=0.0, le=1.0)
    vision_value: Optional[Any] = None
    voice_value: Optional[Any] = None


class ContradictionRecord(BaseModel):
    conflict_id: str
    field_name: str
    conflict_type: Literal[
        "color_family",
        "material_family",
        "quantity_weight",
        "category_identity",
    ]
    vision_value: Any
    voice_value: Any
    severity: Literal["high", "medium"] = "high"
    reason: str
    resolved: bool = False


class ResolutionAuditEntry(BaseModel):
    field: str
    previous_vision_value: Optional[Any] = None
    previous_voice_value: Optional[Any] = None
    confirmed_value: Any
    resolved_at_iso: str


class MultimodalProductRecord(BaseModel):
    product_id: str
    fusion_mode: FusionMode
    contradiction_check_status: ContradictionCheckStatus
    fields: Dict[str, FusedField] = Field(default_factory=dict)
    contradictions: List[ContradictionRecord] = Field(default_factory=list)
    clarification_questions: List[ProductMCQ] = Field(default_factory=list)
    needs_seller_review: List[str] = Field(default_factory=list)
    resolution_audit_log: List[ResolutionAuditEntry] = Field(default_factory=list)
    updated_at_iso: str

