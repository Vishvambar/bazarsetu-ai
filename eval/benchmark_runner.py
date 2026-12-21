"""
BazarSetu V3.0 - Definition of Done (DOD) Benchmark Runner
Evaluates held-out benchmark datasets against quantitative acceptance gates.
"""

from __future__ import annotations
import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from config import CONFIG
from eval.metrics import compute_mask_iou, compute_boundary_f1
from pipeline.orchestrator import System1Pipeline, PipelineExecutionResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BazarSetu.Benchmark")

class BenchmarkRunner:
    def __init__(self):
        self.pipeline = System1Pipeline()

    def run_benchmark(self, dataset_dir: Path) -> Dict[str, Any]:
        dataset_dir = Path(dataset_dir)
        image_files = sorted([
            p for p in dataset_dir.glob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and not p.name.endswith("_mask.png")
        ])

        if not image_files:
            logger.warning(f"No benchmark images found in {dataset_dir}")
            return {}

        logger.info(f"Running benchmark on {len(image_files)} images from {dataset_dir}...")

        ious: List[float] = []
        boundary_f1s: List[float] = []
        delta_e00s: List[float] = []
        gpu_latencies: List[float] = []
        total_latencies: List[float] = []
        models_used: List[str] = []
        unscored_reasons: Dict[str, str] = {}
        attempted_count = len(image_files)
        completed_count = 0
        failed_count = 0

        for img_path in image_files:
            gt_mask_path = dataset_dir / f"{img_path.stem}_mask.png"
            res: PipelineExecutionResult = self.pipeline.process_single(img_path, force=True)
            if res.model_name and res.model_name not in models_used:
                models_used.append(res.model_name)

            if res.status != "COMPLETED":
                failed_count += 1
                unscored_reasons[img_path.name] = f"not evaluated: job status={res.status} ({res.quality_code})"
                continue

            completed_count += 1
            gpu_latencies.append(res.gpu_inference_latency_ms)
            total_latencies.append(res.total_latency_ms)
            delta_e00s.append(res.delta_e00)

            # Evaluate segmentation ONLY when a compatible, readable ground-truth mask exists
            if not gt_mask_path.exists():
                unscored_reasons[img_path.name] = "not evaluated: reference mask missing"
                continue
            if not res.mask_path or not Path(res.mask_path).exists():
                unscored_reasons[img_path.name] = "not evaluated: predicted mask missing"
                continue

            import cv2
            gt = cv2.imread(str(gt_mask_path), cv2.IMREAD_GRAYSCALE)
            pred = cv2.imread(res.mask_path, cv2.IMREAD_GRAYSCALE)
            if gt is None:
                unscored_reasons[img_path.name] = "not evaluated: reference mask unreadable"
                continue
            if pred is None:
                unscored_reasons[img_path.name] = "not evaluated: predicted mask unreadable"
                continue
            if gt.shape != pred.shape:
                unscored_reasons[img_path.name] = (
                    f"not evaluated: incompatible mask shape {pred.shape} != {gt.shape}"
                )
                continue

            ious.append(compute_mask_iou(pred, gt))
            boundary_f1s.append(compute_boundary_f1(pred, gt))

        scored_count = len(ious)
        completion_rate = round(completed_count / attempted_count, 4) if attempted_count else 0.0
        label_coverage = round(scored_count / attempted_count, 4) if attempted_count else 0.0

        avg_iou = float(np.mean(ious)) if ious else None
        avg_f1 = float(np.mean(boundary_f1s)) if boundary_f1s else None
        avg_delta_e = float(np.mean(delta_e00s)) if delta_e00s else None
        avg_gpu_lat = float(np.mean(gpu_latencies)) if gpu_latencies else None
        p95_gpu_lat = float(np.percentile(gpu_latencies, 95)) if gpu_latencies else None
        avg_total_lat = (float(np.mean(total_latencies)) / 1000.0) if total_latencies else None
        p95_total_lat = (float(np.percentile(total_latencies, 95)) / 1000.0) if total_latencies else None

        iou_passed = (avg_iou is not None and avg_iou >= 0.94)
        f1_passed = (avg_f1 is not None and avg_f1 >= 0.92)
        de_passed = (avg_delta_e is not None and avg_delta_e < 3.0)
        gpu_passed = (avg_gpu_lat is not None and avg_gpu_lat < 400.0)
        e2e_passed = (avg_total_lat is not None and avg_total_lat < 3.5)

        all_gates_passed = bool(
            attempted_count > 0
            and failed_count == 0
            and scored_count > 0
            and iou_passed
            and f1_passed
            and de_passed
            and gpu_passed
            and e2e_passed
        )

        report = {
            "total_images": attempted_count,
            "attempted": attempted_count,
            "completed": completed_count,
            "failed": failed_count,
            "scored_count": scored_count,
            "unscored_count": attempted_count - scored_count,
            "completion_rate": completion_rate,
            "label_coverage": label_coverage,
            "models_used": models_used,
            "unscored_reasons": unscored_reasons,
            "metrics": {
                "segmentation_mask_iou": {
                    "value": round(avg_iou, 3) if avg_iou is not None else "not evaluated",
                    "target": ">= 0.94",
                    "passed": iou_passed,
                },
                "boundary_f1_score": {
                    "value": round(avg_f1, 3) if avg_f1 is not None else "not evaluated",
                    "target": ">= 0.92",
                    "passed": f1_passed,
                },
                "color_fidelity_delta_e00": {
                    "value": round(avg_delta_e, 2) if avg_delta_e is not None else "not evaluated",
                    "target": "< 3.0",
                    "passed": de_passed,
                },
                "gpu_inference_latency_ms": {
                    "value": round(avg_gpu_lat, 1) if avg_gpu_lat is not None else "not evaluated",
                    "p95": round(p95_gpu_lat, 1) if p95_gpu_lat is not None else "not evaluated",
                    "target": "< 400 ms",
                    "passed": gpu_passed,
                },
                "total_turnaround_time_s": {
                    "value": round(avg_total_lat, 2) if avg_total_lat is not None else "not evaluated",
                    "p95": round(p95_total_lat, 2) if p95_total_lat is not None else "not evaluated",
                    "target": "< 3.5 s",
                    "passed": e2e_passed,
                },
            },
            "all_gates_passed": all_gates_passed,
        }

        print("\n" + "=" * 60)
        print("BAZARSETU SYSTEM 01 - DEFINITION OF DONE (DOD) REPORT")
        print("=" * 60)
        print(f" attempted={attempted_count} completed={completed_count} failed={failed_count} scored={scored_count}")
        print(f" completion_rate={completion_rate:.2%} label_coverage={label_coverage:.2%} models={models_used}")
        for metric, data in report["metrics"].items():
            status = "PASS" if data["passed"] else ("NOT_EVALUATED" if data["value"] == "not evaluated" else "FAIL")
            print(f" {metric:<28}: {data['value']} (Target {data['target']:<8}) -> {status}")
        print("=" * 60)
        print(f" FINAL STATUS: {'PASSED DOD GATES' if report['all_gates_passed'] else 'GATES NOT MET'}")
        print("=" * 60 + "\n")

        return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./sample_data")
    parser.add_argument("--report_out", type=str, default=None)
    args = parser.parse_args()
    
    runner = BenchmarkRunner()
    report = runner.run_benchmark(Path(args.data_dir))
    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if report.get("all_gates_passed") else 1)

