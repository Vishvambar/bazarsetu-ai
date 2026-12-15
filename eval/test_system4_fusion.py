"""
Offline unit & API tests for System 4 (Multimodal Fusion, Contradiction Detection, Resolution).
"""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from fastapi.testclient import TestClient

import api.server as api_server
from config import CONFIG
from system2.schemas import (
    AuditTelemetry,
    ColorProfile,
    ColorSwatch,
    MarketplaceEnrichment,
    MaterialDetail,
    ONDCDomainCode,
    ONDCTaxonomy,
    PatternAndCraft,
    PhysicalScale,
    ProductIdentity,
    ProductIntelligenceOutput,
    SurfaceFinish,
    TextAndSeals,
)
from system3.asr_provider import ASRResult, MockASRProvider
from system3.engine import System3VoiceEngine
from system3.extractor import RuleBasedVoiceExtractor
from system3.schemas import NormalizedQuantity, VoiceIntelligenceOutput
from system4.fuser import fuse_product_modalities
from system4.resolver import resolve_multimodal_record
from system4.schemas import ContradictionCheckStatus, FusionMode, ProvenanceSource


def _sample_s2(product_id: str) -> ProductIntelligenceOutput:
    return ProductIntelligenceOutput(
        product_id=product_id,
        product_identity=ProductIdentity(
            apparent_product="Terracotta Clay Diya",
            catalog_title_en="Handmade Terracotta Clay Diya",
            description_en="Traditional hand-crafted terracotta oil lamp for festive home lighting.",
            physical_scale=PhysicalScale.HANDHELD,
        ),
        ondc_taxonomy=ONDCTaxonomy(
            domain_code=ONDCDomainCode.HOME_DECOR,
            category="Pottery & Claycraft",
            subcategory="Terracotta Diya",
            generic_name="Terracotta Diya",
            confidence=0.92,
        ),
        color_profile=ColorProfile(
            primary_color=ColorSwatch(name="Terracotta Rust", standard_family="Brown"),
            surface_finish=SurfaceFinish.MATTE,
            color_distribution="solid",
        ),
        materials=[
            MaterialDetail(
                material_name="Terracotta Clay",
                material_family="Clay_Ceramic",
                confidence=0.94,
            )
        ],
        pattern_and_craft=PatternAndCraft(has_pattern=False),
        text_and_seals=TextAndSeals(
            has_visible_text=True,
            visible_text_snippets=["250g"],
            text_legibility_confidence=0.9,
        ),
        marketplace_enrichment=MarketplaceEnrichment(),
        audit_telemetry=AuditTelemetry(
            views_processed=["front_view"],
            overall_confidence=0.91,
        ),
    )


def _write_wav(path: Path) -> None:
    sr = 16000
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(sr):
            val = int(0.25 * math.sin(2.0 * math.pi * 440.0 * i / sr) * 32767)
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


class TestSystem4Fusion(unittest.TestCase):
    def test_full_multimodal_detects_all_4_contradictions_and_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid = "prod_conflict_1"
            meta_dir = root / "products" / pid / "metadata"
            meta_dir.mkdir(parents=True, exist_ok=True)

            s2 = _sample_s2(pid)
            (meta_dir / "system2_intelligence.json").write_text(
                json.dumps({"product_id": pid, "result": s2.model_dump(mode="json")}),
                encoding="utf-8",
            )

            # Conflicting voice: Silk Saree (identity), Silk (material), Blue (color), 500g (weight vs 250g OCR)
            s3 = VoiceIntelligenceOutput(
                product_id=pid,
                status="completed",
                quality_code="OK",
                seller_message="OK",
                quality_gate_mode="wav_pcm",
                extractor_used="rule_based",
                transcript="Blue Silk Saree, half kilo, 1200 rupaye",
                product_name="Blue Silk Saree",
                materials=["Silk"],
                colors=["Blue"],
                weight_or_quantity=NormalizedQuantity(
                    value=500.0, unit="g", raw_text="half kilo", normalized_grams=500.0
                ),
                seller_cost_inr=1200.0,
            )
            (meta_dir / "system3_voice.json").write_text(
                s3.model_dump_json(indent=2), encoding="utf-8"
            )

            fused = fuse_product_modalities(pid, storage_root=root)
            self.assertEqual(fused.fusion_mode, FusionMode.FULL_MULTIMODAL)
            self.assertEqual(fused.contradiction_check_status, ContradictionCheckStatus.EXECUTED)
            conflict_types = {c.conflict_type for c in fused.contradictions}
            self.assertEqual(
                conflict_types,
                {"color_family", "material_family", "quantity_weight", "category_identity"},
            )
            self.assertEqual(len(fused.clarification_questions), 4)

            # Resolve two conflicts
            resolved = resolve_multimodal_record(
                pid,
                answers={
                    "resolve_conflict_color_family": "Brown",
                    "resolve_conflict_material_family": ["Terracotta Clay"],
                },
                storage_root=root,
            )
            self.assertEqual(resolved.fields["primary_color"].value, "Brown")
            self.assertEqual(resolved.fields["primary_color"].provenance, ProvenanceSource.HUMAN_CONFIRMED)
            self.assertEqual(resolved.fields["primary_color"].confidence, 1.0)
            self.assertEqual(len(resolved.resolution_audit_log), 2)

            # Verify raw system2 & system3 JSONs were NOT mutated
            s3_after = VoiceIntelligenceOutput.model_validate_json(
                (meta_dir / "system3_voice.json").read_text(encoding="utf-8")
            )
            self.assertEqual(s3_after.colors, ["Blue"])

            # Idempotent re-fuse preserves human_confirmed fields
            refused = fuse_product_modalities(pid, storage_root=root)
            self.assertEqual(refused.fields["primary_color"].provenance, ProvenanceSource.HUMAN_CONFIRMED)
            self.assertEqual(refused.fields["primary_color"].value, "Brown")
            self.assertEqual(len(refused.resolution_audit_log), 2)

    def test_partial_vision_only_upgradeable_to_full_multimodal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid = "prod_partial_1"
            meta_dir = root / "products" / pid / "metadata"
            meta_dir.mkdir(parents=True, exist_ok=True)

            s2 = _sample_s2(pid)
            (meta_dir / "system2_intelligence.json").write_text(
                json.dumps({"product_id": pid, "result": s2.model_dump(mode="json")}),
                encoding="utf-8",
            )

            vision_only = fuse_product_modalities(pid, storage_root=root)
            self.assertEqual(vision_only.fusion_mode, FusionMode.VISION_ONLY)
            self.assertEqual(vision_only.contradiction_check_status, ContradictionCheckStatus.SKIPPED_PARTIAL_INPUT)
            self.assertEqual(vision_only.contradictions, [])
            self.assertTrue(any(q.purpose == "complete_catalog" for q in vision_only.clarification_questions))

            # Confirm price manually before voice arrives
            resolve_multimodal_record(pid, answers={"seller_cost_inr": 350.0}, storage_root=root)

            # Later voice arrives -> upgrades to full_multimodal while preserving human_confirmed price
            s3 = VoiceIntelligenceOutput(
                product_id=pid,
                status="completed",
                quality_code="OK",
                seller_message="OK",
                quality_gate_mode="wav_pcm",
                extractor_used="rule_based",
                product_name="Terracotta Diya",
                materials=["Terracotta Clay"],
                colors=["Brown"],
                seller_cost_inr=300.0,
            )
            (meta_dir / "system3_voice.json").write_text(s3.model_dump_json(indent=2), encoding="utf-8")

            upgraded = fuse_product_modalities(pid, storage_root=root)
            self.assertEqual(upgraded.fusion_mode, FusionMode.FULL_MULTIMODAL)
            self.assertEqual(upgraded.contradiction_check_status, ContradictionCheckStatus.EXECUTED)
            self.assertEqual(upgraded.fields["seller_cost_inr"].value, 350.0)
            self.assertEqual(upgraded.fields["seller_cost_inr"].provenance, ProvenanceSource.HUMAN_CONFIRMED)

    def test_fastapi_system3_and_system4_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig_storage = CONFIG.storage_root
            orig_s3 = api_server.system3_engine
            try:
                CONFIG.storage_root = root
                asr = MockASRProvider(
                    default_result=ASRResult(
                        text="Terracotta Diya, brown clay, half kilo, 300 rupaye",
                        language="hi",
                        duration=1.0,
                        no_speech_prob=0.04,
                    )
                )
                api_server.system3_engine = System3VoiceEngine(
                    storage_root=root,
                    asr_provider=asr,
                    extractor=RuleBasedVoiceExtractor(),
                )

                wav_path = root / "voice.wav"
                _write_wav(wav_path)

                with TestClient(api_server.app) as client:
                    # 1. /fuse before any data -> 404
                    r404 = client.post("/api/v1/system4/fuse/prod_api_s34")
                    self.assertEqual(r404.status_code, 404)

                    # 2. /system3/voice -> 200 OK
                    with open(wav_path, "rb") as f:
                        r_s3 = client.post(
                            "/api/v1/system3/voice/prod_api_s34",
                            files=[("files", ("voice.wav", f, "audio/wav"))],
                            data={"step_labels": ["name"]},
                        )
                    self.assertEqual(r_s3.status_code, 200)
                    body_s3 = r_s3.json()
                    self.assertEqual(body_s3["status"], "completed")
                    self.assertEqual(body_s3["result"]["weight_or_quantity"]["normalized_grams"], 500.0)

                    # 3. /fuse (voice_only) -> 200 OK
                    r_fuse = client.post("/api/v1/system4/fuse/prod_api_s34")
                    self.assertEqual(r_fuse.status_code, 200)
                    self.assertEqual(r_fuse.json()["result"]["fusion_mode"], "voice_only")

                    # 4. /resolve -> 200 OK
                    r_res = client.post(
                        "/api/v1/system4/resolve/prod_api_s34",
                        json={"answers": {"dimensions": "6x6 inch"}},
                    )
                    self.assertEqual(r_res.status_code, 200)
                    res_data = r_res.json()["result"]
                    self.assertEqual(res_data["fields"]["dimensions"]["provenance"], "human_confirmed")
                    self.assertEqual(len(res_data["resolution_audit_log"]), 1)
            finally:
                CONFIG.storage_root = orig_storage
                api_server.system3_engine = orig_s3


if __name__ == "__main__":
    unittest.main()

