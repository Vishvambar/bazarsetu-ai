"""BazarSetu V3.0 - System 4 (Multimodal Fusion & Contradiction Detection)."""

from system4.contradiction_detector import detect_contradictions, generate_clarification_mcqs
from system4.fuser import fuse_product_modalities
from system4.resolver import resolve_multimodal_record
from system4.schemas import (
    ContradictionCheckStatus,
    ContradictionRecord,
    FusedField,
    FusionMode,
    MultimodalProductRecord,
    ProvenanceSource,
    ResolutionAuditEntry,
)

__all__ = [
    "ContradictionCheckStatus",
    "ContradictionRecord",
    "FusedField",
    "FusionMode",
    "MultimodalProductRecord",
    "ProvenanceSource",
    "ResolutionAuditEntry",
    "detect_contradictions",
    "fuse_product_modalities",
    "generate_clarification_mcqs",
    "resolve_multimodal_record",
]

