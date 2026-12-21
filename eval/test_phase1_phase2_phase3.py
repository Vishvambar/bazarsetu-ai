"""
Regression & End-to-End Verification Suite for Phases 1, 2, and 3.
Uses temporary storage and synthetic fixtures exclusively (never touches real storage/ or .env).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import api.server as api_server
from config import CONFIG
from core.store import DurableStore
from eval.benchmark_runner import BenchmarkRunner
from eval.metrics import compute_boundary_f1 as eval_boundary_f1, compute_mask_iou as eval_mask_iou
from eval.prepare_benchmark import create_synthetic_artisan_benchmark
from pipeline.orchestrator import System1Pipeline
from pipeline.stage_b_quality import QualityGateStage
from pipeline.stage_cd_segmentation import BiRefNetSegmenter
from pipeline.stage_f_polish import PhotographicPolishStage
from pipeline.stage_g_rendering import MarketplaceRenderingStage
from pipeline.stage_h_fidelity import FidelityVerificationStage
from system2.engine import normalize_wire_payload
from system2.question_generator import apply_mcq_answers, generate_product_mcqs
from system2.schemas import ProductIntelligenceOutput
from system2.taxonomy_grounder import TaxonomyGrounder
from system3.unit_normalizer import parse_production_days
from system4.contradiction_detector import detect_contradictions
from system4.resolver import resolve_multimodal_record
from system6.pricing import CostBreakdownInput, calculate_bulk_tiers, calculate_pricing


def _sample_s2_dict(
    product_id: str,
    title: str = "Brass Kalash",
    category: str = "Metalware",
    domain: str = "ONDC:RET16",
    material: str = "Brass",
    color: str = "Gold",
    seals=None,
) -> dict:
    return {
        "product_id": product_id,
        "product_identity": {
            "apparent_product": title,
            "catalog_title_en": title,
            "description_en": f"Handcrafted {title} made by Indian artisans.",
            "composition_type": "single_item",
            "set_contents": [],
            "physical_scale": "tabletop",
        },
        "ondc_taxonomy": {
            "domain_code": domain,
            "category": category,
            "subcategory": title,
            "generic_name": title,
            "confidence": 0.91,
        },
        "color_profile": {
            "primary_color": {"name": color, "standard_family": color},
            "secondary_colors": [],
            "surface_finish": "matte",
            "color_distribution": "solid",
        },
        "materials": [
            {
                "material_name": material,
                "material_family": material,
                "location": "main_body",
                "confidence": 0.9,
            }
        ],
        "pattern_and_craft": {
            "has_pattern": False,
            "pattern_categories": [],
            "craft_techniques": [],
        },
        "structural_components": [],
        "text_and_seals": {
            "has_visible_text": bool(seals),
            "certification_seals": seals if seals is not None else [],
            "visible_text_snippets": [],
            "text_legibility_confidence": 0.9,
            "needs_highres_label_crop": False,
        },
        "marketplace_enrichment": {},
        "audit_telemetry": {
            "views_processed": ["front_view"],
            "overall_confidence": 0.9,
            "needs_seller_review": [],
        },
    }


def _sample_s3_dict(
    product_id: str,
    title: str = "Handwoven Silk Saree",
    material: str = "Cotton",
    price_inr: float = 2200.0,
) -> dict:
    return {
        "product_id": product_id,
        "status": "completed",
        "quality_code": "OK",
        "quality_gate_mode": "full_pcm",
        "extractor_used": "mock",
        "seller_message": "Voice note processed.",
        "detected_language": "hi",
        "audio_segments": [],
        "raw_transcript": f"{title} {material} {price_inr}",
        "materials": [material] if material else [],
        "product_name_en": title,
        "seller_cost_inr": price_inr,
        "field_confidence": {},
        "needs_seller_review": [],
    }


class Phase1Phase2Phase3Tests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Phase 1.1 — Honest metrics & model provenance
    # ------------------------------------------------------------------
    def test_stage_h_and_eval_metrics_honest_mask_handling(self) -> None:
        stage_h = FidelityVerificationStage()
        img = np.full((64, 64, 3), 120, dtype=np.uint8)
        mask_pred = np.zeros((64, 64), dtype=np.uint8)
        mask_pred[16:48, 16:48] = 255

        # Missing reference mask -> not evaluated (None), never fabricated 0.95/0.96
        res_missing = stage_h.verify(img, img, mask_pred, ground_truth_mask=None)
        self.assertFalse(res_missing.segmentation_evaluated)
        self.assertIsNone(res_missing.boundary_f1)
        self.assertIsNone(res_missing.mask_iou)
        self.assertTrue(bool(res_missing.metric_note))

        # Shape mismatch -> not evaluated (None)
        wrong_shape = np.zeros((32, 32), dtype=np.uint8)
        res_mismatch = stage_h.verify(img, img, mask_pred, ground_truth_mask=wrong_shape)
        self.assertFalse(res_mismatch.segmentation_evaluated)
        self.assertIsNone(res_mismatch.boundary_f1)
        self.assertIsNone(res_mismatch.mask_iou)

        # Valid identical pair -> evaluated and equals 1.0
        res_valid = stage_h.verify(img, img, mask_pred, ground_truth_mask=mask_pred.copy())
        self.assertTrue(res_valid.segmentation_evaluated)
        self.assertAlmostEqual(res_valid.boundary_f1, 1.0, places=3)
        self.assertAlmostEqual(res_valid.mask_iou, 1.0, places=3)

        # eval/metrics.py rejects shape mismatch cleanly
        with self.assertRaises(ValueError):
            eval_mask_iou(mask_pred, wrong_shape)
        with self.assertRaises(ValueError):
            eval_boundary_f1(mask_pred, wrong_shape)

    def test_cpu_grabcut_fallback_reports_honest_model_provenance(self) -> None:
        eng = BiRefNetSegmenter()
        img = np.full((120, 120, 3), 240, dtype=np.uint8)
        cv2.rectangle(img, (35, 35), (85, 85), (40, 80, 160), -1)
        res = eng.segment(img)
        self.assertEqual(res.model_name, "GrabCut-Fallback")
        self.assertEqual(res.model_version, "opencv_grabcut_v1")

    def test_benchmark_runner_tracks_unscored_and_failed_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            # Image 1: valid 512x512 with missing mask
            img1 = np.full((512, 512, 3), 220, dtype=np.uint8)
            cv2.circle(img1, (256, 256), 120, (50, 90, 180), -1)
            cv2.imwrite(str(data_dir / "01_missing.jpg"), img1)
            # Image 2: valid 512x512 with incompatible mask shape
            cv2.imwrite(str(data_dir / "02_badshape.jpg"), img1)
            cv2.imwrite(str(data_dir / "02_badshape_mask.png"), np.zeros((40, 40), dtype=np.uint8))
            # Image 3: too-small image -> fails ingestion cleanly (failed_count=1)
            tiny = np.full((60, 60, 3), 200, dtype=np.uint8)
            cv2.imwrite(str(data_dir / "03_tiny_fail.jpg"), tiny)

            old_root = CONFIG.storage_root
            try:
                CONFIG.storage_root = data_dir / "store"
                runner = BenchmarkRunner()
                report = runner.run_benchmark(data_dir)
                self.assertEqual(report["attempted"], 3)
                self.assertEqual(report["failed"], 1)
                self.assertEqual(report["scored_count"], 0)
                self.assertEqual(report["unscored_count"], 3)
                self.assertFalse(report["all_gates_passed"])
                self.assertIn("GrabCut-Fallback", report["models_used"])
            finally:
                CONFIG.storage_root = old_root

    def test_prepare_benchmark_synthetic_silk_tassels_aligned(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            create_synthetic_artisan_benchmark(out_dir)
            img = cv2.imread(str(out_dir / "03_handloom_silk.jpg"))
            mask = cv2.imread(str(out_dir / "03_handloom_silk_mask.png"), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(img)
            self.assertIsNotNone(mask)
            # Bottom tassel zone (y=755..815) must match between foreground pixels and mask
            tassel_mask = mask[755:815, :] > 127
            self.assertTrue(np.any(tassel_mask))
            bg_ref = np.array([200, 205, 210], dtype=np.float32)
            diff = np.linalg.norm(img[755:815, :].astype(np.float32) - bg_ref, axis=-1)
            self.assertGreater(float(diff[tassel_mask].mean()), 25.0)

    # ------------------------------------------------------------------
    # Phase 1.2 — Image & job correctness
    # ------------------------------------------------------------------
    def test_stage_f_gamma_and_stage_g_shadow_and_speckle(self) -> None:
        stage_f = PhotographicPolishStage()
        dark_img = np.full((64, 64, 3), 64, dtype=np.uint8)
        dark_mask = np.full((64, 64), 255, dtype=np.uint8)
        polished = stage_f.process(dark_img, dark_mask)
        self.assertGreater(float(polished.polished_bgr.mean()), 64.0)

        stage_g = MarketplaceRenderingStage()
        cutout = np.zeros((200, 200, 4), dtype=np.uint8)
        # Main object + single alpha=1 corner speckle
        cutout[60:140, 60:140] = (40, 120, 200, 255)
        cutout[0, 0] = (0, 0, 0, 1)
        rendered = stage_g.render(cutout)
        # Speckle at (0,0) must not expand rendered object bbox to canvas origin
        gray_out = cv2.cvtColor(rendered.marketplace_image, cv2.COLOR_BGR2GRAY)
        obj_mask = (gray_out < 245).astype(np.uint8)
        ys, xs = np.where(obj_mask > 0)
        self.assertGreater(int(xs.min()), 20)
        self.assertGreater(int(ys.min()), 20)
        self.assertTrue(rendered.shadow_applied)

        # Contact shadow region below the object center should be darker than the white top-left corner
        shadow_row = min(int(ys.max()), gray_out.shape[0] - 1)
        mid_x = (int(xs.min()) + int(xs.max())) // 2
        self.assertLess(int(gray_out[shadow_row, mid_x]), int(gray_out[0, 0]))

    def test_stage_b_read_error_and_orchestrator_write_error(self) -> None:
        qg = QualityGateStage()
        with tempfile.TemporaryDirectory() as td:
            res = qg.evaluate_file(Path(td) / "missing_file.jpg")
            self.assertEqual(res.feedback_code, "READ_ERROR")

            img_path = Path(td) / "ok.png"
            img = np.full((600, 600, 3), 235, dtype=np.uint8)
            cv2.rectangle(img, (150, 150), (450, 450), (40, 80, 180), -1)
            cv2.imwrite(str(img_path), img)

            old_root = CONFIG.storage_root
            try:
                CONFIG.storage_root = Path(td) / "store"
                pipe = System1Pipeline()
                with patch("pipeline.orchestrator.cv2.imwrite", return_value=False):
                    out = pipe.process_single(img_path, product_id="write_fail_test", force=True)
                self.assertEqual(out.status, "FAILED")
                self.assertEqual(out.quality_code, "WRITE_ERROR")
            finally:
                CONFIG.storage_root = old_root

    # ------------------------------------------------------------------
    # Phase 2.4 & 2.5 — System 2, System 3, System 4 hardening
    # ------------------------------------------------------------------
    def test_system2_hardening_seals_domain_and_word_boundaries(self) -> None:
        raw = _sample_s2_dict("p_s2", domain="BAD_DOMAIN", seals="Silk Mark")
        raw["ondc_taxonomy"]["confidence"] = float("nan")
        # Pass compact wire shape to trigger coercion & fallback flagging
        compact = {
            "title": "Silk Saree",
            "desc": "Handwoven saree",
            "domain": "BAD_DOMAIN",
            "cat": "Handloom Sarees",
            "sub": "Saree",
            "color": "Red",
            "mat": "Silk",
            "scale": "draped_fabric",
            "seals": "Silk Mark",
            "conf": float("nan"),
        }
        norm = normalize_wire_payload(compact, product_id="p_s2", views_used=["front_view"])
        self.assertEqual(norm["text_and_seals"]["certification_seals"], ["Silk Mark"])
        self.assertIn("ondc_taxonomy.domain_code", norm["audit_telemetry"]["needs_seller_review"])
        self.assertEqual(norm["audit_telemetry"]["overall_confidence"], 0.0)

        # "sandalwood" must not match "sandal" footwear rule
        sandal_box = ProductIntelligenceOutput.model_validate(
            _sample_s2_dict("p_sw", title="Carved Sandalwood Box", category="Woodwork", domain="ONDC:RET16", material="Wood")
        )
        grounder = TaxonomyGrounder(encoder=None, preload_priors=False)
        grounded = grounder.ground(sandal_box, compute_priors=False)
        self.assertEqual(grounded.output.ondc_taxonomy.domain_code.value, "ONDC:RET16")

        # MCQ preserves detected seals and handles ASCII hyphen in verify_category
        saree = ProductIntelligenceOutput.model_validate(
            _sample_s2_dict("p_sr", title="Silk Saree", category="Handloom Sarees", domain="ONDC:RET12", material="Silk", seals=["Handloom Mark"])
        )
        saree.audit_telemetry.needs_seller_review = ["text_and_seals.certification_seals"]
        mcqs = generate_product_mcqs(saree)
        seal_mcq = next(m for m in mcqs if m.question_id == "verify_certification_seals")
        self.assertIn("Handloom Mark", [o.value for o in seal_mcq.options])

        confirmed, _ = apply_mcq_answers(saree, {"verify_category": "Home Decor - Metalware"})
        self.assertEqual(confirmed.ondc_taxonomy.domain_code.value, "ONDC:RET16")

    def test_system3_devanagari_weeks_and_system4_identity_and_material(self) -> None:
        self.assertEqual(parse_production_days("दो सप्ताह"), 14.0)

        s2_kalash = ProductIntelligenceOutput.model_validate(
            _sample_s2_dict("p_k", title="Brass Kalash", material="Brass", color="Gold")
        )
        s3_idol = _sample_s3_dict("p_k", title="Brass Idol", material="Brass", price_inr=950.0)
        from system3.schemas import VoiceIntelligenceOutput
        v_idol = VoiceIntelligenceOutput.model_validate(s3_idol)
        conflicts_same = detect_contradictions(s2_kalash, v_idol)
        self.assertFalse(any(c.conflict_id == "product_identity_mismatch" for c in conflicts_same))

        s2_silk = ProductIntelligenceOutput.model_validate(
            _sample_s2_dict("p_m", title="Silk Saree", category="Handloom Sarees", domain="ONDC:RET12", material="Silk")
        )
        v_cotton = VoiceIntelligenceOutput.model_validate(
            _sample_s3_dict("p_m", title="Silk Saree", material="Cotton", price_inr=1800.0)
        )
        conflicts_mat = detect_contradictions(s2_silk, v_cotton)
        self.assertTrue(any(c.conflict_id == "conflict_material_family" for c in conflicts_mat))

    # ------------------------------------------------------------------
    # Phase 1.3 + Phase 2.6 + Phase 3.8 — API security, E2E seller demo & persistence
    # ------------------------------------------------------------------
    def test_end_to_end_seller_demo_security_and_durability(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_root = Path(td)
            old_root = CONFIG.storage_root
            old_store_file = api_server.CATALOG_STORE_FILE
            old_catalog = dict(api_server.CATALOG_DB)
            old_s2_db = dict(api_server.SYSTEM2_JOBS_DB)
            old_jobs_db = dict(api_server.JOBS_DB)
            try:
                CONFIG.storage_root = tmp_root
                api_server.CATALOG_STORE_FILE = tmp_root / "active_listings.json"
                api_server.CATALOG_DB.clear()
                api_server.SYSTEM2_JOBS_DB.clear()
                api_server.JOBS_DB.clear()
                api_server.pipeline_engine = None
                api_server.durable_store = None
                api_server.durable_store_path = None

                client = TestClient(api_server.app)

                # 1. Private static protection
                (tmp_root / "active_listings.json").write_text("{}", encoding="utf-8")
                self.assertEqual(client.get("/storage/active_listings.json").status_code, 403)
                self.assertEqual(client.get("/storage/bazarsetu.db").status_code, 403)
                self.assertEqual(client.get("/uploads/secret.jpg").status_code, 403)

                # 2. Traversal & uncontained path checks
                self.assertEqual(
                    client.post("/api/v1/system2/analyze", json={"product_id": "../evil"}).status_code,
                    400,
                )
                self.assertEqual(
                    client.post("/api/v1/system2/search-duplicates", json={"image_path": "/etc/passwd"}).status_code,
                    400,
                )

                # 3. Honest local publish + seller scoping + inverted price band rejection
                bad_payload = {
                    "catalog_id": "cat_bad",
                    "title_en": "Bad Band",
                    "description_en": "Test",
                    "floor_price": 500,
                    "fair_price": 400,
                    "premium_price": 600,
                }
                self.assertEqual(client.post("/api/v1/bpp/publish", json=bad_payload).status_code, 422)

                good_payload = {
                    "catalog_id": "cat_s1",
                    "title_en": "Brass Diya",
                    "description_en": "Handmade brass diya",
                    "floor_price": 400,
                    "fair_price": 550,
                    "premium_price": 750,
                }
                pub = client.post("/api/v1/bpp/publish", json=good_payload, headers={"X-Seller-Id": "seller_a"})
                self.assertEqual(pub.status_code, 200)
                self.assertEqual(pub.json()["status"], "LOCAL_LISTING_SAVED")
                self.assertEqual(pub.json()["external_marketplace_status"], "NOT_SUBMITTED")

                # Cross-seller isolation
                self.assertEqual(
                    client.delete("/api/v1/bpp/listings/cat_s1", headers={"X-Seller-Id": "seller_b"}).status_code,
                    403,
                )
                self.assertEqual(
                    client.get("/api/v1/bpp/listings", headers={"X-Seller-Id": "seller_b"}).json()["count"],
                    0,
                )

                # 4. Exact-asset approval & no empty dir creation on 404
                self.assertEqual(
                    client.post("/v1/products/missing_prod/approve", json={"seller_approved": True}).status_code,
                    404,
                )
                self.assertFalse((tmp_root / "products" / "missing_prod").exists())

                meta_dir = tmp_root / "products" / "multi_p" / "metadata"
                meta_dir.mkdir(parents=True, exist_ok=True)
                (meta_dir / "asset_a_metadata.json").write_text(json.dumps({"asset_id": "asset_a"}), encoding="utf-8")
                (meta_dir / "asset_b_metadata.json").write_text(json.dumps({"asset_id": "asset_b"}), encoding="utf-8")
                app_res = client.post(
                    "/v1/products/multi_p/approve",
                    json={"seller_approved": True, "asset_id": "asset_a"},
                    headers={"X-Seller-Id": "seller_a"},
                )
                self.assertEqual(app_res.status_code, 200)
                self.assertEqual(app_res.json()["asset_id"], "asset_a")
                self.assertEqual(
                    json.loads((meta_dir / "asset_a_metadata.json").read_text())["seller_approval_status"],
                    "APPROVED_SAHI_HAI",
                )
                self.assertNotIn(
                    "seller_approval_status",
                    json.loads((meta_dir / "asset_b_metadata.json").read_text()),
                )

                # 5. E2E Photo + Voice Demo with Conflict -> Block -> Resolve -> Pricing -> Approve -> Idempotent Save
                pid = "demo_saree_01"
                p_meta = tmp_root / "products" / pid / "metadata"
                p_meta.mkdir(parents=True, exist_ok=True)
                s2_out = _sample_s2_dict(pid, title="Handwoven Silk Saree", category="Handloom Sarees", domain="ONDC:RET12", material="Silk")
                (p_meta / "system2_intelligence.json").write_text(json.dumps({"result": s2_out}), encoding="utf-8")
                s3_out = _sample_s3_dict(pid, title="Handwoven Silk Saree", material="Cotton", price_inr=2200.0)
                (p_meta / "system3_voice.json").write_text(json.dumps(s3_out), encoding="utf-8")

                # Build draft (auto-runs S4 fuse -> detects high-severity material_conflict)
                draft_resp = client.post(
                    f"/api/v1/drafts/{pid}",
                    json={
                        "cost_input": {
                            "material_cost_inr": 800,
                            "labor_cost_inr": 500,
                            "packaging_cost_inr": 100,
                            "overhead_cost_inr": 100,
                            "desired_margin_pct": 25.0,
                        }
                    },
                    headers={"X-Seller-Id": "seller_a"},
                )
                self.assertEqual(draft_resp.status_code, 200)
                self.assertTrue(any("conflict_material_family" in b for b in draft_resp.json()["blockers"]))

                # Approval MUST be blocked (HTTP 409)
                blocked_app = client.post(
                    f"/api/v1/drafts/{pid}/approve",
                    json={"expected_version": draft_resp.json()["draft"]["draft_version"]},
                    headers={"X-Seller-Id": "seller_a"},
                )
                self.assertEqual(blocked_app.status_code, 409)

                # Seller resolves conflict in S4 + rebuilds draft
                res_s4 = client.post(
                    f"/api/v1/system4/resolve/{pid}",
                    json={"answers": {"materials": "Silk"}},
                )
                self.assertEqual(res_s4.status_code, 200)

                draft_resp2 = client.post(
                    f"/api/v1/drafts/{pid}",
                    json={
                        "cost_input": {
                            "material_cost_inr": 800,
                            "labor_cost_inr": 500,
                            "packaging_cost_inr": 100,
                            "overhead_cost_inr": 100,
                            "desired_margin_pct": 25.0,
                        }
                    },
                    headers={"X-Seller-Id": "seller_a"},
                )
                self.assertEqual(draft_resp2.status_code, 200)
                self.assertEqual(draft_resp2.json()["blockers"], [])
                v_num = draft_resp2.json()["draft"]["draft_version"]

                # Resolver allowlist check
                with self.assertRaises(ValueError):
                    resolve_multimodal_record(pid, {"bogus_key": "x"}, storage_root=tmp_root)

                # Standalone deterministic pricing + optional bulk tiers
                pr_resp = client.post(
                    "/api/v1/pricing/calculate",
                    json={
                        "cost_input": {
                            "material_cost_inr": 800,
                            "labor_cost_inr": 500,
                            "packaging_cost_inr": 100,
                            "overhead_cost_inr": 100,
                            "desired_margin_pct": 25.0,
                        },
                        "include_bulk_tiers": True,
                    },
                )
                self.assertEqual(pr_resp.status_code, 200)
                self.assertEqual(pr_resp.json()["pricing"]["recommended_price_inr"], 2000.0)
                self.assertEqual(len(pr_resp.json()["bulk_tiers"]), 3)

                # Approve exact draft_version and save locally twice (idempotent)
                ok_app = client.post(
                    f"/api/v1/drafts/{pid}/approve",
                    json={"expected_version": v_num},
                    headers={"X-Seller-Id": "seller_a"},
                )
                self.assertEqual(ok_app.status_code, 200)

                save1 = client.post(f"/api/v1/drafts/{pid}/save-local", headers={"X-Seller-Id": "seller_a"})
                save2 = client.post(f"/api/v1/drafts/{pid}/save-local", headers={"X-Seller-Id": "seller_a"})
                self.assertEqual(save1.status_code, 200)
                self.assertEqual(save2.status_code, 200)
                self.assertEqual(save1.json()["status"], "LOCAL_LISTING_SAVED")
                self.assertEqual(save1.json()["external_marketplace_status"], "NOT_SUBMITTED")

                # 6. Restart durability check (close & reopen SQLite DB)
                db_path = tmp_root / "bazarsetu.db"
                api_server.get_durable_store().close()
                reopened = DurableStore(db_path)
                try:
                    listings = reopened.list_listings(seller_id="seller_a")
                    ids = [x["catalog_id"] for x in listings]
                    self.assertEqual(ids.count(pid), 1)
                    self.assertIsNotNone(reopened.get_draft(pid))
                finally:
                    reopened.close()
            finally:
                if api_server.durable_store is not None:
                    try:
                        api_server.durable_store.close()
                    except Exception:
                        pass
                CONFIG.storage_root = old_root
                api_server.CATALOG_STORE_FILE = old_store_file
                api_server.CATALOG_DB.clear()
                api_server.CATALOG_DB.update(old_catalog)
                api_server.SYSTEM2_JOBS_DB.clear()
                api_server.SYSTEM2_JOBS_DB.update(old_s2_db)
                api_server.JOBS_DB.clear()
                api_server.JOBS_DB.update(old_jobs_db)
                api_server.pipeline_engine = None
                api_server.durable_store = None
                api_server.durable_store_path = None


if __name__ == "__main__":
    unittest.main()
