"""
BazarSetu V3.0 - System 3 Voice Intelligence Engine.
Orchestrates:
  1. Immutable audio archival via ProductMasterManager.store_audio
  2. Pre-ASR audio quality gate (size, magic bytes, duration, silence, clipping)
  3. Provider-agnostic ASR transcription (GroqWhisperProvider / MockASRProvider)
  4. Post-ASR speech gate (no_speech_prob / empty transcript)
  5. Swappable attribute extraction + deterministic unit/price post-processing
  6. Persistence to storage/products/{product_id}/metadata/system3_voice.json
     (only when quality passes; quality_rejected never overwrites valid saved data)
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from config import CONFIG
from core.product_master import ProductMasterManager, resolve_within_base
from system3.asr_provider import ASRProvider, ASRResult, GroqWhisperProvider
from system3.audio_quality import check_post_asr_quality, check_pre_asr_quality
from system3.extractor import RuleBasedVoiceExtractor, VoiceExtractor, compute_missing_fields
from system3.schemas import ASRTranscriptSegment, AudioQualityReport, VoiceIntelligenceOutput
from system3.unit_normalizer import normalize_voice_attributes

logger = logging.getLogger("BazarSetu.System3Engine")


@dataclass
class UploadedClipInput:
    source_path: Path
    step_label: Optional[str] = None
    language_hint: Optional[str] = None


class System3VoiceEngine:
    def __init__(
        self,
        storage_root: Optional[Path] = None,
        asr_provider: Optional[ASRProvider] = None,
        extractor: Optional[VoiceExtractor] = None,
    ):
        self.storage_root = Path(storage_root) if storage_root else CONFIG.storage_root
        self.master_manager = ProductMasterManager(self.storage_root)
        self.asr_provider = asr_provider or GroqWhisperProvider()
        self.extractor = extractor or RuleBasedVoiceExtractor()

    def archive_and_transcribe(
        self,
        product_id: str,
        clips: Sequence[UploadedClipInput],
    ) -> tuple[Optional[VoiceIntelligenceOutput], List[ASRTranscriptSegment], Dict[str, str], Optional[str]]:
        """
        Phase 1 (no GPU 1 lock needed): Archive audio, run pre-ASR gate, run ASR, run post-ASR gate.
        Returns (rejected_output_or_none, segments, step_transcripts, detected_language).
        """
        if not clips:
            rejected = VoiceIntelligenceOutput(
                product_id=product_id,
                status="quality_rejected",
                quality_code="AUDIO_EMPTY",
                seller_message="No audio clips provided. Please record your product description.",
                quality_gate_mode="header_only",
                extractor_used=self.extractor.name,
            )
            return rejected, [], {}, None

        segments: List[ASRTranscriptSegment] = []
        step_transcripts: Dict[str, str] = {}
        detected_language: Optional[str] = None

        for idx, clip in enumerate(clips):
            clip_id = f"clip_{idx}_{uuid.uuid4().hex[:8]}"
            archived_path, sha256 = self.master_manager.store_audio(
                product_id=product_id,
                source_path=clip.source_path,
                clip_id=clip_id,
                step_label=clip.step_label,
            )

            pre_report: AudioQualityReport = check_pre_asr_quality(
                archived_path, step_label=clip.step_label
            )
            if not pre_report.passed:
                seg = ASRTranscriptSegment(
                    step_label=clip.step_label,
                    audio_path=str(archived_path),
                    sha256=sha256,
                    quality_report=pre_report,
                )
                segments.append(seg)
                rejected = VoiceIntelligenceOutput(
                    product_id=product_id,
                    status="quality_rejected",
                    quality_code=pre_report.quality_code,
                    seller_message=pre_report.seller_message,
                    quality_gate_mode=pre_report.quality_gate_mode,
                    extractor_used=self.extractor.name,
                    clips=segments,
                )
                return rejected, segments, step_transcripts, detected_language

            asr_res: ASRResult = self.asr_provider.transcribe(
                archived_path,
                language=clip.language_hint,
                step_label=clip.step_label,
            )
            post_report = check_post_asr_quality(
                base_report=pre_report,
                transcript_text=asr_res.text,
                duration=asr_res.duration,
                no_speech_prob=asr_res.no_speech_prob,
                step_label=clip.step_label,
            )
            seg = ASRTranscriptSegment(
                step_label=clip.step_label,
                audio_path=str(archived_path),
                sha256=sha256,
                text=asr_res.text,
                language=asr_res.language,
                duration=asr_res.duration,
                avg_logprob=asr_res.avg_logprob,
                no_speech_prob=asr_res.no_speech_prob,
                quality_report=post_report,
            )
            segments.append(seg)

            if not post_report.passed:
                rejected = VoiceIntelligenceOutput(
                    product_id=product_id,
                    status="quality_rejected",
                    quality_code=post_report.quality_code,
                    seller_message=post_report.seller_message,
                    quality_gate_mode=post_report.quality_gate_mode,
                    extractor_used=self.extractor.name,
                    clips=segments,
                )
                return rejected, segments, step_transcripts, detected_language

            if asr_res.language and not detected_language:
                detected_language = asr_res.language
            if clip.step_label:
                step_transcripts[clip.step_label] = asr_res.text

        return None, segments, step_transcripts, detected_language

    def extract_and_persist(
        self,
        product_id: str,
        segments: List[ASRTranscriptSegment],
        step_transcripts: Dict[str, str],
        detected_language: Optional[str],
    ) -> VoiceIntelligenceOutput:
        """Phase 2: Extract structured attributes, normalize units, and persist system3_voice.json."""
        full_transcript = ". ".join(s.text for s in segments if s.text).strip()
        extracted = self.extractor.extract(
            product_id=product_id,
            transcript=full_transcript,
            step_transcripts=step_transcripts,
            detected_language=detected_language,
        )
        normalized = normalize_voice_attributes(extracted, full_transcript)

        gate_modes = [s.quality_report.quality_gate_mode for s in segments]
        gate_mode = gate_modes[0] if len(set(gate_modes)) == 1 and gate_modes else "+".join(dict.fromkeys(gate_modes))

        final_out = normalized.model_copy(
            update={
                "clips": segments,
                "quality_gate_mode": gate_mode or "wav_pcm",
                "detected_language": detected_language or normalized.detected_language,
                "transcript": full_transcript,
            }
        )
        final_out = final_out.model_copy(
            update={"missing_fields": compute_missing_fields(final_out)}
        )

        dirs = self.master_manager.init_bundle(product_id)
        out_path = resolve_within_base(dirs["metadata"], "system3_voice.json")
        out_path.write_text(
            json.dumps(final_out.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Persisted System 3 voice intelligence: %s", out_path)
        return final_out

    def process_clips(
        self,
        product_id: str,
        clips: Sequence[UploadedClipInput],
    ) -> VoiceIntelligenceOutput:
        """Full synchronous pipeline convenience method (archival + quality + ASR + extraction)."""
        rejected, segments, step_transcripts, detected_language = self.archive_and_transcribe(
            product_id=product_id,
            clips=clips,
        )
        if rejected is not None:
            return rejected
        return self.extract_and_persist(
            product_id=product_id,
            segments=segments,
            step_transcripts=step_transcripts,
            detected_language=detected_language,
        )

