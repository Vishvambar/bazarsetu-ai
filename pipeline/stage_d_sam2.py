"""
BazarSetu V3.0 - Stage D Fallback: Interactive SAM 2 Tap Refinement
Accepts single or multi-point normalized (x, y) Keep/Remove pins to refine intricate edges.
Falls back to GrabCut interactive mask refinement when SAM 2 weights are unavailable.
"""

from __future__ import annotations
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
import torch

from config import CONFIG
from core.device import DEVICE_MGR

logger = logging.getLogger("BazarSetu.SAM2Refiner")


@dataclass
class RefinementResult:
    refined_mask: np.ndarray       # uint8 0-255 mask
    refined_cutout: np.ndarray     # 4-channel BGRA
    latency_ms: float
    method_used: str


class SAM2InteractiveRefiner:
    def __init__(self, device: Optional[torch.device] = None, weights_path: Optional[Path] = None):
        self.device = device or DEVICE_MGR.get_device(0)
        self.weights_path = Path(weights_path or CONFIG.models.sam2_weights_path)
        self.predictor = None
        self._init_predictor()

    def _init_predictor(self):
        if not DEVICE_MGR.has_cuda:
            self.predictor = None
            return

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            if self.weights_path.exists():
                logger.info(f"Loading SAM 2 from {self.weights_path} onto {self.device}...")
                model = build_sam2(CONFIG.models.sam2_config_name, str(self.weights_path), device=self.device)
                self.predictor = SAM2ImagePredictor(model)
                logger.info("SAM 2 Interactive Predictor ready (local weights).")
                return

            logger.info("Local SAM 2 weights not found; attempting Hugging Face 'facebook/sam2.1-hiera-base-plus'...")
            self.predictor = SAM2ImagePredictor.from_pretrained(
                "facebook/sam2.1-hiera-base-plus",
                device=self.device,
            )
            logger.info("SAM 2 Interactive Predictor ready (Hugging Face).")
        except Exception as e:
            logger.warning(f"Could not load SAM 2: {e}. GrabCut interactive fallback active.")
            self.predictor = None

    def refine_tap(
        self,
        image_bgr: np.ndarray,
        current_mask: np.ndarray,
        norm_x: float,
        norm_y: float,
        is_foreground: bool = True,
    ) -> RefinementResult:
        """Single-point convenience wrapper around refine_points."""
        return self.refine_points(
            image_bgr=image_bgr,
            current_mask=current_mask,
            points=[(norm_x, norm_y, is_foreground)],
        )

    def refine_points(
        self,
        image_bgr: np.ndarray,
        current_mask: np.ndarray,
        points: List[Tuple[float, float, bool]],
    ) -> RefinementResult:
        """
        Refines segmentation given a list of (norm_x, norm_y, is_foreground) pins.
        """
        h, w = image_bgr.shape[:2]
        start_time = time.perf_counter()

        if not points:
            b, g, r = cv2.split(image_bgr)
            cutout = cv2.merge([b, g, r, current_mask])
            return RefinementResult(
                refined_mask=current_mask,
                refined_cutout=cutout,
                latency_ms=0.0,
                method_used="NO_POINTS",
            )

        pixel_coords: List[List[float]] = []
        labels: List[int] = []
        for norm_x, norm_y, is_fg in points:
            px = int(np.clip(norm_x * w, 0, w - 1))
            py = int(np.clip(norm_y * h, 0, h - 1))
            pixel_coords.append([float(px), float(py)])
            labels.append(1 if is_fg else 0)

        if self.predictor is not None and DEVICE_MGR.has_cuda:
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    self.predictor.set_image(image_rgb)
                    point_coords = np.array(pixel_coords, dtype=np.float32)
                    point_labels = np.array(labels, dtype=np.int32)
                    masks, _, _ = self.predictor.predict(
                        point_coords=point_coords,
                        point_labels=point_labels,
                        multimask_output=False,
                    )
            refined_mask = (masks[0] * 255).astype(np.uint8)
            method = "SAM2_FP16"
        else:
            # Interactive GrabCut seeded from current_mask + user Keep/Remove pins
            gc_mask = np.where(
                current_mask > 127, cv2.GC_PR_FGD, cv2.GC_PR_BGD
            ).astype(np.uint8)
            radius = max(4, int(max(w, h) * 0.03))
            for (px_f, py_f), lbl in zip(pixel_coords, labels):
                cv2.circle(
                    gc_mask,
                    (int(px_f), int(py_f)),
                    radius,
                    cv2.GC_FGD if lbl == 1 else cv2.GC_BGD,
                    thickness=-1,
                )

            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(
                    image_bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK
                )
                refined_mask = np.where(
                    (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
                ).astype(np.uint8)
            except Exception as e:
                logger.debug(f"GrabCut interactive fallback failed ({e}); applying local brush.")
                refined_mask = current_mask.copy()
                for (px_f, py_f), lbl in zip(pixel_coords, labels):
                    cv2.circle(
                        refined_mask,
                        (int(px_f), int(py_f)),
                        radius,
                        255 if lbl == 1 else 0,
                        thickness=-1,
                    )

            refined_mask = cv2.GaussianBlur(refined_mask, (5, 5), 0)
            refined_mask = np.where(refined_mask > 127, 255, 0).astype(np.uint8)
            method = "GRABCUT_INTERACTIVE"

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        b, g, r = cv2.split(image_bgr)
        refined_cutout = cv2.merge([b, g, r, refined_mask])

        return RefinementResult(
            refined_mask=refined_mask,
            refined_cutout=refined_cutout,
            latency_ms=latency_ms,
            method_used=method,
        )
