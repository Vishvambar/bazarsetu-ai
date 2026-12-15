"""
Offline unit tests for System 3 (Voice Intelligence) & ProductMaster audio archival.
"""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from core.product_master import ProductMasterManager
from system3.asr_provider import ASRResult, MockASRProvider
from system3.audio_quality import check_pre_asr_quality
from system3.engine import System3VoiceEngine, UploadedClipInput
from system3.extractor import Gemma4VoiceExtractor, RuleBasedVoiceExtractor
from system3.schemas import VoiceIntelligenceOutput
from system3.unit_normalizer import normalize_voice_attributes


def _write_pcm_wav(
    path: Path,
    duration_s: float = 1.0,
    sample_rate: int = 16000,
    amplitude: float = 0.25,
    freq_hz: float = 440.0,
) -> None:
    n_frames = int(duration_s * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            val = int(max(-1.0, min(1.0, amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))) * 32767)
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


class TestSystem3Voice(unittest.TestCase):
    def test_store_audio_immutable_and_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = ProductMasterManager(root)
            src = root / "sample.wav"
            _write_pcm_wav(src)

            dest, sha = mgr.store_audio("prod_audio_1", src, "clip_0", step_label="name")
            self.assertTrue(dest.exists())
            self.assertEqual(len(sha), 64)
            self.assertIn("/audio/", str(dest))
            self.assertTrue(dest.name.endswith("_name.wav"))

            with self.assertRaises(ValueError):
                mgr.store_audio("../escape", src, "clip_0")

            bad_ext = root / "sample.exe"
            bad_ext.write_bytes(b"MZ")
            with self.assertRaises(ValueError):
                mgr.store_audio("prod_audio_1", bad_ext, "clip_1")

    def test_audio_quality_gate_wav_and_compressed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good_wav = root / "good.wav"
            silent_wav = root / "silent.wav"
            short_wav = root / "short.wav"
            clipped_wav = root / "clipped.wav"
            bad_ogg = root / "fake.ogg"
            good_ogg = root / "good.ogg"

            _write_pcm_wav(good_wav, duration_s=1.2, amplitude=0.25)
            _write_pcm_wav(silent_wav, duration_s=1.2, amplitude=0.0)
            _write_pcm_wav(short_wav, duration_s=0.2, amplitude=0.25)
            _write_pcm_wav(clipped_wav, duration_s=1.0, amplitude=1.0)
            bad_ogg.write_bytes(b"NOT_OGG_DATA")
            good_ogg.write_bytes(b"OggS\x00\x02" + b"\x00" * 64)

            self.assertTrue(check_pre_asr_quality(good_wav).passed)

            rep_silent = check_pre_asr_quality(silent_wav, step_label="material")
            self.assertFalse(rep_silent.passed)
            self.assertEqual(rep_silent.quality_code, "AUDIO_SILENT")
            self.assertIn("[material]", rep_silent.seller_message)

            rep_short = check_pre_asr_quality(short_wav, step_label="name")
            self.assertFalse(rep_short.passed)
            self.assertEqual(rep_short.quality_code, "AUDIO_TOO_SHORT")
            self.assertIn("[name]", rep_short.seller_message)

            rep_clip = check_pre_asr_quality(clipped_wav)
            self.assertFalse(rep_clip.passed)
            self.assertEqual(rep_clip.quality_code, "AUDIO_CLIPPED")

            rep_bad_ogg = check_pre_asr_quality(bad_ogg)
            self.assertFalse(rep_bad_ogg.passed)
            self.assertEqual(rep_bad_ogg.quality_code, "AUDIO_CORRUPT")

            with patch("system3.audio_quality.shutil.which", return_value=None):
                rep_good_ogg = check_pre_asr_quality(good_ogg)
            self.assertTrue(rep_good_ogg.passed)
            self.assertEqual(rep_good_ogg.quality_gate_mode, "groq_post_asr")

    def test_unit_normalizer_hindi_marathi_english(self) -> None:
        base = VoiceIntelligenceOutput(
            product_id="p1",
            status="completed",
            quality_code="OK",
            seller_message="OK",
            quality_gate_mode="wav_pcm",
            extractor_used="rule_based",
        )
        out1 = normalize_voice_attributes(base, "This is half kilo brass bowl, 5x5 inch, 3 din, 450 rupaye")
        self.assertIsNotNone(out1.weight_or_quantity)
        self.assertEqual(out1.weight_or_quantity.normalized_grams, 500.0)
        self.assertEqual(out1.dimensions, "5x5 inch")
        self.assertEqual(out1.production_time_days, 3.0)
        self.assertEqual(out1.seller_cost_inr, 450.0)

        out2 = normalize_voice_attributes(base, "पाव किलो पांढरा तांदूळ, दोन दिवस, ₹120")
        self.assertIsNotNone(out2.weight_or_quantity)
        self.assertEqual(out2.weight_or_quantity.normalized_grams, 250.0)
        self.assertEqual(out2.production_time_days, 2.0)
        self.assertEqual(out2.seller_cost_inr, 120.0)

        out3 = normalize_voice_attributes(base, "adha kilo terracotta pot")
        self.assertEqual(out3.weight_or_quantity.normalized_grams, 500.0)

    def test_engine_4_step_and_quality_rejection_preserves_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips_dir = root / "inputs"
            clips_dir.mkdir()
            wavs = {}
            for step in ("name", "material", "pricing", "dimensions"):
                p = clips_dir / f"{step}.wav"
                _write_pcm_wav(p, duration_s=1.0, amplitude=0.25)
                wavs[step] = p

            asr = MockASRProvider(
                responses_by_step={
                    "name": ASRResult(text="Chanderi Silk Saree", language="en", duration=1.0, no_speech_prob=0.05),
                    "material": ASRResult(text="Pure red silk with zari work", language="en", duration=1.0, no_speech_prob=0.05),
                    "pricing": ASRResult(text="2500 rupaye, 5 din", language="hi", duration=1.0, no_speech_prob=0.05),
                    "dimensions": ASRResult(text="half kilo", language="hi", duration=1.0, no_speech_prob=0.05),
                }
            )
            # Gemma4VoiceExtractor with no loaded LLM falls back cleanly to RuleBasedVoiceExtractor
            extractor = Gemma4VoiceExtractor(system2_engine=None, fallback=RuleBasedVoiceExtractor())
            engine = System3VoiceEngine(storage_root=root, asr_provider=asr, extractor=extractor)

            out = engine.process_clips(
                "prod_s3_test",
                [
                    UploadedClipInput(wavs["name"], step_label="name"),
                    UploadedClipInput(wavs["material"], step_label="material"),
                    UploadedClipInput(wavs["pricing"], step_label="pricing"),
                    UploadedClipInput(wavs["dimensions"], step_label="dimensions"),
                ],
            )
            self.assertEqual(out.status, "completed")
            self.assertEqual(out.product_name, "Chanderi Silk Saree")
            self.assertIn("Silk", out.materials)
            self.assertIn("Red", out.colors)
            self.assertEqual(out.seller_cost_inr, 2500.0)
            self.assertEqual(out.production_time_days, 5.0)
            self.assertEqual(out.weight_or_quantity.normalized_grams, 500.0)
            self.assertEqual(out.missing_fields, [])

            s3_json = root / "products" / "prod_s3_test" / "metadata" / "system3_voice.json"
            self.assertTrue(s3_json.exists())
            saved_before = s3_json.read_text(encoding="utf-8")

            # Now send a silent clip -> must reject and NOT overwrite valid system3_voice.json
            silent_wav = clips_dir / "silent.wav"
            _write_pcm_wav(silent_wav, duration_s=1.0, amplitude=0.0)
            rejected = engine.process_clips(
                "prod_s3_test",
                [UploadedClipInput(silent_wav, step_label="pricing")],
            )
            self.assertEqual(rejected.status, "quality_rejected")
            self.assertEqual(rejected.quality_code, "AUDIO_SILENT")
            self.assertIn("[pricing]", rejected.seller_message)
            self.assertEqual(s3_json.read_text(encoding="utf-8"), saved_before)


if __name__ == "__main__":
    unittest.main()

