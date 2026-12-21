"""
BazarSetu V3.0 - Stage H: Automated Fidelity Verification
Verifies Delta E00 color fidelity, boundary preservation, and structural fidelity.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np

from config import VerificationConfig, CONFIG

logger = logging.getLogger("BazarSetu.Fidelity")

@dataclass
class FidelityVerificationResult:
    verified: bool
    delta_e00: float
    boundary_f1: Optional[float]
    mask_iou: Optional[float]
    rejection_reason: Optional[str] = None
    segmentation_evaluated: bool = False
    metric_note: Optional[str] = None

def compute_delta_e00(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    """
    Computes CIEDE2000 color difference between two RGB pixel sets.
    Target: Delta E00 < 3.0
    """
    try:
        from skimage import color
        lab1 = color.rgb2lab(rgb1.reshape(-1, 1, 3) / 255.0)
        lab2 = color.rgb2lab(rgb2.reshape(-1, 1, 3) / 255.0)
        delta_e = color.deltaE_ciede2000(lab1, lab2)
        return float(np.mean(delta_e))
    except Exception as e:
        logger.debug(f"Falling back to simplified Euclidean LAB delta: {e}")
        # Standard CIELAB scaling approximation from OpenCV uint8 LAB
        lab1 = cv2.cvtColor(rgb1.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab2 = cv2.cvtColor(rgb2.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        diff = lab1 - lab2
        diff[:, :, 0] *= (100.0 / 255.0)
        return float(np.mean(np.linalg.norm(diff, axis=2)))

def compute_boundary_f1(
    mask_pred: np.ndarray,
    mask_ref: Optional[np.ndarray] = None,
    tolerance_px: int = 4,
) -> Optional[float]:
    """
    Computes boundary F1 score against a reference mask.
    Returns None when no compatible reference mask is supplied (never fabricates a score).
    """
    if mask_ref is None or mask_pred.shape != mask_ref.shape:
        return None

    p_bin = (mask_pred > 128).astype(np.uint8)
    g_bin = (mask_ref > 128).astype(np.uint8)
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    b_pred = cv2.morphologyEx(p_bin, cv2.MORPH_GRADIENT, k1) > 0
    b_ref = cv2.morphologyEx(g_bin, cv2.MORPH_GRADIENT, k1) > 0

    pred_count = int(b_pred.sum())
    ref_count = int(b_ref.sum())
    if pred_count == 0 and ref_count == 0:
        return 1.0
    if pred_count == 0 or ref_count == 0:
        return 0.0

    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance_px + 1, 2 * tolerance_px + 1))
    b_pred_dil = cv2.dilate(b_pred.astype(np.uint8), k_tol) > 0
    b_ref_dil = cv2.dilate(b_ref.astype(np.uint8), k_tol) > 0

    intersection_p = int(np.logical_and(b_pred, b_ref_dil).sum())
    intersection_r = int(np.logical_and(b_ref, b_pred_dil).sum())
    precision = intersection_p / (pred_count + 1e-6)
    recall = intersection_r / (ref_count + 1e-6)
    if precision + recall == 0.0:
        return 0.0
    return float(2 * (precision * recall) / (precision + recall))

class FidelityVerificationStage:
    def __init__(self, config: Optional[VerificationConfig] = None):
        self.cfg = config or CONFIG.verification

    def verify(
        self,
        original_bgr: np.ndarray,
        polished_bgr: np.ndarray,
        alpha_mask: np.ndarray,
        ground_truth_mask: Optional[np.ndarray] = None
    ) -> FidelityVerificationResult:
        """
        Automated Gate:
        - Always evaluates runtime color fidelity (Delta E00) on foreground pixels.
        - Evaluates segmentation IoU / Boundary F1 ONLY when a compatible reference mask is provided.
        """
        fg_indices = np.where(alpha_mask > 128)
        if len(fg_indices[0]) < 100:
            return FidelityVerificationResult(
                verified=False,
                delta_e00=999.0,
                boundary_f1=None,
                mask_iou=None,
                rejection_reason="Foreground product region too small or empty.",
                segmentation_evaluated=False,
                metric_note="not evaluated: empty or tiny foreground mask",
            )

        # Safe BGR -> RGB conversion on flattened (N, 3) pixels
        orig_fg_rgb = original_bgr[fg_indices][:, ::-1]
        polished_fg_rgb = polished_bgr[fg_indices][:, ::-1]

        # Subsample deterministically on very large images to bound CPU time
        if orig_fg_rgb.shape[0] > 50000:
            step = max(1, orig_fg_rgb.shape[0] // 50000)
            orig_fg_rgb = orig_fg_rgb[::step]
            polished_fg_rgb = polished_fg_rgb[::step]

        delta_e = compute_delta_e00(orig_fg_rgb, polished_fg_rgb)

        seg_evaluated = False
        metric_note: Optional[str] = None
        boundary_f1: Optional[float] = None
        iou: Optional[float] = None

        if ground_truth_mask is None:
            metric_note = "not evaluated: no reference mask provided"
        elif ground_truth_mask.shape != alpha_mask.shape:
            metric_note = (
                f"not evaluated: incompatible reference mask shape "
                f"{ground_truth_mask.shape} != {alpha_mask.shape}"
            )
        else:
            seg_evaluated = True
            boundary_f1 = compute_boundary_f1(alpha_mask, ground_truth_mask)
            intersection = np.logical_and(alpha_mask > 128, ground_truth_mask > 128).sum()
            union = np.logical_or(alpha_mask > 128, ground_truth_mask > 128).sum()
            iou = 1.0 if union == 0 else float(intersection / union)

        passed = True
        rejection_reasons = []

        if delta_e >= self.cfg.max_delta_e00:
            passed = False
            rejection_reasons.append(f"Color shift Delta E00 ({delta_e:.2f}) exceeds threshold ({self.cfg.max_delta_e00})")

        if seg_evaluated and boundary_f1 is not None and boundary_f1 < self.cfg.min_boundary_f1:
            passed = False
            rejection_reasons.append(f"Boundary F1 ({boundary_f1:.3f}) below threshold ({self.cfg.min_boundary_f1})")

        if seg_evaluated and iou is not None and iou < self.cfg.min_segmentation_iou:
            passed = False
            rejection_reasons.append(f"Segmentation IoU ({iou:.3f}) below threshold ({self.cfg.min_segmentation_iou})")

        reason = "; ".join(rejection_reasons) if rejection_reasons else None

        return FidelityVerificationResult(
            verified=passed,
            delta_e00=delta_e,
            boundary_f1=boundary_f1,
            mask_iou=iou,
            rejection_reason=reason,
            segmentation_evaluated=seg_evaluated,
            metric_note=metric_note,
        )

