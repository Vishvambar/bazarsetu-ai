"""
BazarSetu V3.0 - System 3 Swappable Voice Attribute Extractor.
Provides:
  - VoiceExtractor (ABC)
  - RuleBasedVoiceExtractor (deterministic offline/CPU fallback)
  - Gemma4VoiceExtractor (uses loaded GPU 1 Gemma 4 when available, else falls back)
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from system3.schemas import VoiceIntelligenceOutput

logger = logging.getLogger("BazarSetu.System3Extractor")

_MATERIAL_KEYWORDS = {
    "terracotta": "Terracotta Clay",
    "clay": "Clay",
    "mitti": "Terracotta Clay",
    "मिट्टी": "Terracotta Clay",
    "टेराकोटा": "Terracotta Clay",
    "ceramic": "Ceramic",
    "brass": "Brass",
    "peetal": "Brass",
    "pital": "Brass",
    "पीतल": "Brass",
    "copper": "Copper",
    "tamba": "Copper",
    "तांबा": "Copper",
    "तांबे": "Copper",
    "bronze": "Bronze",
    "kansa": "Bronze",
    "silk": "Silk",
    "resham": "Silk",
    "रेशम": "Silk",
    "सिल्क": "Silk",
    "paithani": "Paithani Silk",
    "cotton": "Cotton",
    "sooti": "Cotton",
    "सूती": "Cotton",
    "कॉटन": "Cotton",
    "wood": "Wood",
    "wooden": "Wood",
    "lakdi": "Wood",
    "lakadi": "Wood",
    "लकड़ी": "Wood",
    "लाकूड": "Wood",
    "sheesham": "Sheesham Wood",
    "teak": "Teak Wood",
    "bamboo": "Bamboo",
    "baans": "Bamboo",
    "बांस": "Bamboo",
    "leather": "Leather",
    "chamda": "Leather",
    "marble": "Marble",
    "stone": "Stone",
    "patthar": "Stone",
    "silver": "Silver",
    "chandi": "Silver",
    "चांदी": "Silver",
    "gold": "Gold",
    "zari": "Zari",
    "जरी": "Zari",
    "glass": "Glass",
    "kaanch": "Glass",
}

_COLOR_KEYWORDS = {
    "red": "Red",
    "laal": "Red",
    "lal": "Red",
    "लाल": "Red",
    "crimson": "Red",
    "maroon": "Red",
    "blue": "Blue",
    "neela": "Blue",
    "nila": "Blue",
    "नीला": "Blue",
    "green": "Green",
    "hara": "Green",
    "hirva": "Green",
    "हरा": "Green",
    "yellow": "Yellow",
    "peela": "Yellow",
    "pila": "Yellow",
    "पिवळा": "Yellow",
    "पीला": "Yellow",
    "orange": "Orange",
    "narangi": "Orange",
    "kesari": "Orange",
    "bhagwa": "Orange",
    "pink": "Pink",
    "gulabi": "Pink",
    "गुलाबी": "Pink",
    "purple": "Purple",
    "baingani": "Purple",
    "white": "White",
    "safed": "White",
    "pandhra": "White",
    "सफेद": "White",
    "black": "Black",
    "kala": "Black",
    "kaala": "Black",
    "काला": "Black",
    "brown": "Brown",
    "bhura": "Brown",
    "gold": "Gold",
    "golden": "Gold",
    "soneri": "Gold",
    "sunehra": "Gold",
    "silver": "Silver",
    "chandi": "Silver",
    "grey": "Grey",
    "gray": "Grey",
    "beige": "Beige",
    "cream": "Beige",
}


def compute_missing_fields(output: VoiceIntelligenceOutput) -> List[str]:
    missing: List[str] = []
    if not output.product_name:
        missing.append("product_name")
    if not output.materials:
        missing.append("materials")
    if not output.colors:
        missing.append("colors")
    if not output.dimensions and output.weight_or_quantity is None:
        missing.append("dimensions_or_weight")
    if output.seller_cost_inr is None:
        missing.append("seller_cost_inr")
    return missing


class VoiceExtractor(ABC):
    name: str = "base"

    @abstractmethod
    def extract(
        self,
        product_id: str,
        transcript: str,
        step_transcripts: Dict[str, str],
        detected_language: Optional[str] = None,
    ) -> VoiceIntelligenceOutput:
        """Extract structured attributes from transcript(s)."""


class RuleBasedVoiceExtractor(VoiceExtractor):
    """Deterministic keyword & regex extractor requiring zero GPU or network."""

    name = "rule_based"

    def extract(
        self,
        product_id: str,
        transcript: str,
        step_transcripts: Dict[str, str],
        detected_language: Optional[str] = None,
    ) -> VoiceIntelligenceOutput:
        combined_lower = transcript.lower()

        materials: List[str] = []
        for kw, canonical in _MATERIAL_KEYWORDS.items():
            if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", combined_lower, re.IGNORECASE):
                if canonical not in materials:
                    materials.append(canonical)

        colors: List[str] = []
        for kw, canonical in _COLOR_KEYWORDS.items():
            if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", combined_lower, re.IGNORECASE):
                if canonical not in colors:
                    colors.append(canonical)

        product_name: Optional[str] = None
        if step_transcripts.get("name"):
            raw_name = step_transcripts["name"].strip(" .,!?")
            product_name = raw_name[:80] if raw_name else None
        elif transcript.strip():
            first_clause = re.split(r"[,.\n;]", transcript.strip())[0].strip()
            if first_clause:
                product_name = first_clause[:80]

        out = VoiceIntelligenceOutput(
            product_id=product_id,
            status="completed",
            quality_code="OK",
            seller_message="Voice description processed.",
            quality_gate_mode="pending",
            extractor_used=self.name,
            detected_language=detected_language,
            transcript=transcript,
            product_name=product_name,
            materials=materials,
            colors=colors,
        )
        out.missing_fields = compute_missing_fields(out)
        return out


class Gemma4VoiceExtractor(VoiceExtractor):
    """Uses loaded GPU 1 Gemma 4 (text-only) when available, else falls back to RuleBasedVoiceExtractor."""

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

    def extract(
        self,
        product_id: str,
        transcript: str,
        step_transcripts: Dict[str, str],
        detected_language: Optional[str] = None,
    ) -> VoiceIntelligenceOutput:
        if not self.is_llm_ready or not transcript.strip():
            return self._fallback.extract(
                product_id=product_id,
                transcript=transcript,
                step_transcripts=step_transcripts,
                detected_language=detected_language,
            )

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
                temperature=0.1,
                max_tokens=220,
            )
            content = resp["choices"][0]["message"]["content"]
            match = re.search(r"\{.*\}", content, re.DOTALL)
            if not match:
                raise ValueError("No JSON object in Gemma 4 voice extraction response")
            data = json.loads(match.group(0))
            out = VoiceIntelligenceOutput(
                product_id=product_id,
                status="completed",
                quality_code="OK",
                seller_message="Voice description processed.",
                quality_gate_mode="pending",
                extractor_used=self.name,
                detected_language=detected_language,
                transcript=transcript,
                product_name=data.get("product_name"),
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
            return self._fallback.extract(
                product_id=product_id,
                transcript=transcript,
                step_transcripts=step_transcripts,
                detected_language=detected_language,
            )

