import tempfile
import unittest
from pathlib import Path

from core.product_master import (
    FidelityMetricsRecord,
    ProcessingAssetRecord,
    ProductMasterManager,
    QualityMetricsRecord,
    resolve_within_base,
    safe_path_segment,
)


class ProductMasterSecurityTests(unittest.TestCase):
    def test_safe_path_segment_rejects_traversal_and_separators(self):
        for bad in ("", ".", "..", "../etc", "foo/bar", r"foo\bar", "bad\x00id"):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                safe_path_segment(bad)

        self.assertEqual(safe_path_segment("prod_123-ABC.v1"), "prod_123-ABC.v1")

    def test_manager_blocks_traversal_and_allows_valid_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = ProductMasterManager(root)

            for bad_id in ("../escape", "../../etc", "nested/id", ".."):
                with self.assertRaises(ValueError):
                    mgr.init_bundle(bad_id)

            src = root / "sample.png"
            src.write_bytes(b"fake-png-bytes")

            dest, digest = mgr.store_original("prod_001", src, "asset_01")
            self.assertTrue(dest.exists())
            self.assertTrue(dest.resolve().is_relative_to((root / "products").resolve()))
            self.assertEqual(len(digest), 64)

            with self.assertRaises(ValueError):
                mgr.store_original("prod_001", src, "../evil_asset")

            rec = ProcessingAssetRecord(
                asset_id="asset_01",
                product_id="prod_001",
                original_sha256=digest,
                created_at_iso="2026-12-06T00:00:00Z",
                model_name="BiRefNet",
                model_version="v1",
                gpu_inference_latency_ms=10.0,
                total_processing_latency_ms=20.0,
                quality_metrics=QualityMetricsRecord(
                    sharpness_variance=100.0,
                    mean_luminance=128.0,
                    product_coverage_ratio=0.5,
                    edge_margin_px=12,
                    quality_code="OK",
                    passed=True,
                ),
                fidelity_metrics=FidelityMetricsRecord(
                    delta_e00=1.0,
                    boundary_f1=0.95,
                    mask_iou=0.92,
                    verified=True,
                ),
            )
            meta = mgr.save_metadata(rec)
            self.assertTrue(meta.exists())
            self.assertTrue(meta.resolve().is_relative_to((root / "products").resolve()))

    def test_resolve_within_base_blocks_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "products"
            base.mkdir()
            with self.assertRaises(ValueError):
                resolve_within_base(base, "..", "outside")


if __name__ == "__main__":
    unittest.main()

