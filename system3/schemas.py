"""
BazarSetu V3.0 - System 3 Voice Intelligence Schemas (Pydantic v2).
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class VoiceStepLabel(str, Enum):
    NAME = "name"
    MATERIAL = "material"
    PRICING = "pricing"
    DIMENSIONS = "dimensions"
    FULL_DESCRIPTION = "full_description"


class AudioQualityReport(BaseModel):
    passed: bool
    quality_code: str
    seller_message: str
    quality_gate_mode: str
    file_size_bytes: int
    duration_seconds: Optional[float] = None
    rms_dbfs: Optional[float] = None
    peak_dbfs: Optional[float] = None


class ASRTranscriptSegment(BaseModel):
    step_label: Optional[str] = None
    audio_path: str
    sha256: str
    text: str = ""
    language: Optional[str] = None
    duration: Optional[float] = None
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    quality_report: AudioQualityReport


class NormalizedQuantity(BaseModel):
    value: float
    unit: str
    raw_text: str
    normalized_grams: Optional[float] = None


class VoiceIntelligenceOutput(BaseModel):
    product_id: str
    status: str  # "completed" | "quality_rejected"
    quality_code: str
    seller_message: str
    quality_gate_mode: str
    extractor_used: str
    detected_language: Optional[str] = None
    transcript: str = ""
    clips: List[ASRTranscriptSegment] = Field(default_factory=list)
    product_name: Optional[str] = None
    materials: List[str] = Field(default_factory=list)
    colors: List[str] = Field(default_factory=list)
    dimensions: Optional[str] = None
    weight_or_quantity: Optional[NormalizedQuantity] = None
    production_time_days: Optional[float] = None
    seller_cost_inr: Optional[float] = None
    missing_fields: List[str] = Field(default_factory=list)

