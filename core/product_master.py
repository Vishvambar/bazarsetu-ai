"""
BazarSetu V3.0 - Immutable Product Master (Stage E)
Manages the write-protected asset bundle and audit metadata.
"""

from __future__ import annotations
import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("BazarSetu.ProductMaster")

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_EXT_RE = re.compile(r"^\.[a-z0-9]{1,8}$")
_SAFE_CHAR_MAP = {c: c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"}


def safe_path_segment(value: str, label: str = "identifier") -> str:
    """Validate a single path segment so it cannot contain separators or traversal tokens."""
    if not isinstance(value, str):
        raise ValueError(f"Invalid {label}: expected string.")
    cleaned = value.strip()
    if (
        not cleaned
        or len(cleaned) > 128
        or cleaned in (".", "..")
        or cleaned.startswith(".")
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or not _SAFE_SEGMENT_RE.fullmatch(cleaned)
    ):
        raise ValueError(f"Unsafe {label}: {value!r}")
    return "".join(_SAFE_CHAR_MAP[ch] for ch in cleaned)


def resolve_within_base(base_dir: Path, *parts: str) -> Path:
    """Join validated path segments under [base_dir] and enforce containment."""
    base_str = os.path.realpath(os.path.abspath(str(base_dir)))
    safe_parts = [safe_path_segment(part, f"path_segment[{idx}]") for idx, part in enumerate(parts)]
    fullpath = os.path.normpath(os.path.join(base_str, *safe_parts))
    if fullpath != base_str and not fullpath.startswith(base_str + os.sep):
        raise ValueError(f"Path traversal blocked: {fullpath} escapes {base_str}")
    real_target = os.path.realpath(fullpath)
    if real_target != base_str and not real_target.startswith(base_str + os.sep):
        raise ValueError(f"Path traversal blocked: {real_target} escapes {base_str}")
    return Path(real_target)

@dataclass
class QualityMetricsRecord:
    sharpness_variance: float
    mean_luminance: float
    product_coverage_ratio: float
    edge_margin_px: int
    quality_code: str
    passed: bool

@dataclass
class FidelityMetricsRecord:
    delta_e00: float
    boundary_f1: Optional[float]
    mask_iou: Optional[float]
    verified: bool
    segmentation_evaluated: bool = False
    metric_note: Optional[str] = None
    record_schema_version: str = "v3.1"

@dataclass
class ProcessingAssetRecord:
    asset_id: str
    product_id: str
    original_sha256: str
    created_at_iso: str
    model_name: str
    model_version: str
    gpu_inference_latency_ms: float
    total_processing_latency_ms: float
    quality_metrics: QualityMetricsRecord
    fidelity_metrics: FidelityMetricsRecord
    file_paths: Dict[str, str] = field(default_factory=dict)
    bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    seller_approval_status: str = "PENDING_SELLER_REVIEW"

class ProductMasterManager:
    """
    Ensures non-destructive storage and enforces directory layout:
    products/{product_id}/
      ├── original/
      ├── masks/
      ├── cutouts/
      ├── marketplace/
      ├── thumbnails/
      └── metadata/
    """
    def __init__(self, storage_root: Path):
        self.storage_root = Path(storage_root).resolve()
        self.products_root = self.storage_root / "products"
        self.products_root.mkdir(parents=True, exist_ok=True)

    def init_bundle(self, product_id: str) -> Dict[str, Path]:
        base = resolve_within_base(self.products_root, product_id)
        dirs = {
            "root": base,
            "original": base / "original",
            "masks": base / "masks",
            "cutouts": base / "cutouts",
            "marketplace": base / "marketplace",
            "thumbnails": base / "thumbnails",
            "audio": base / "audio",
            "metadata": base / "metadata",
        }
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return dirs

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        norm_path = os.path.normpath(os.path.abspath(str(file_path)))
        h = hashlib.sha256()
        with open(norm_path, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
        return h.hexdigest()

    def store_original(self, product_id: str, source_path: Path, asset_id: str) -> Tuple[Path, str]:
        """Copies original raw image to write-protected original/ dir and returns destination and hash."""
        dirs = self.init_bundle(product_id)
        safe_asset_id = safe_path_segment(asset_id, "asset_id")
        raw_ext = source_path.suffix.lower() if source_path.suffix else ".jpg"
        ext = raw_ext if _SAFE_EXT_RE.fullmatch(raw_ext) else ".jpg"
        orig_base = os.path.realpath(str(dirs["original"]))
        dest_str = os.path.normpath(os.path.join(orig_base, f"{safe_asset_id}_original{ext}"))
        if not dest_str.startswith(orig_base + os.sep):
            raise ValueError(f"Path traversal blocked: {dest_str}")
        dest_path = Path(dest_str)
        src_str = os.path.normpath(os.path.abspath(str(source_path)))

        shutil.copy2(src_str, dest_str)
        # Mark read-only for protection (chmod 444)
        try:
            os.chmod(dest_str, 0o444)
        except Exception as e:
            logger.debug(f"Could not set read-only permission: {e}")

        file_hash = self.compute_sha256(dest_path)
        logger.info(f"Stored immutable original: {dest_path} (SHA-256: {file_hash[:12]}...)")
        return dest_path, file_hash

    _ALLOWED_AUDIO_EXTS = frozenset({".wav", ".m4a", ".ogg", ".mp3"})

    def store_audio(
        self,
        product_id: str,
        source_path: Path,
        clip_id: str,
        step_label: Optional[str] = None,
    ) -> Tuple[Path, str]:
        """Copies raw uploaded audio untouched into write-protected audio/ dir and returns destination and SHA-256."""
        dirs = self.init_bundle(product_id)
        safe_clip_id = safe_path_segment(clip_id, "clip_id")
        raw_ext = source_path.suffix.lower() if source_path.suffix else ""
        if raw_ext not in self._ALLOWED_AUDIO_EXTS:
            raise ValueError(
                f"Unsupported audio extension {raw_ext!r}; allowed: {sorted(self._ALLOWED_AUDIO_EXTS)}"
            )
        suffix_part = ""
        if step_label is not None and step_label.strip():
            safe_step = safe_path_segment(step_label.strip(), "step_label")
            suffix_part = f"_{safe_step}"

        audio_base = os.path.realpath(str(dirs["audio"]))
        dest_str = os.path.normpath(
            os.path.join(audio_base, f"{safe_clip_id}{suffix_part}{raw_ext}")
        )
        if not dest_str.startswith(audio_base + os.sep):
            raise ValueError(f"Path traversal blocked: {dest_str}")
        dest_path = Path(dest_str)
        src_str = os.path.normpath(os.path.abspath(str(source_path)))

        shutil.copy2(src_str, dest_str)
        try:
            os.chmod(dest_str, 0o444)
        except Exception as e:
            logger.debug(f"Could not set read-only permission on audio: {e}")

        file_hash = self.compute_sha256(dest_path)
        logger.info(f"Stored immutable audio: {dest_path} (SHA-256: {file_hash[:12]}...)")
        return dest_path, file_hash

    def save_metadata(self, record: ProcessingAssetRecord) -> Path:
        dirs = self.init_bundle(record.product_id)
        safe_asset_id = safe_path_segment(record.asset_id, "asset_id")
        meta_file = resolve_within_base(dirs["metadata"], f"{safe_asset_id}_metadata.json")
        tmp_file = meta_file.with_name(f".{safe_asset_id}_{os.getpid()}.tmp")
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(asdict(record), f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, meta_file)
        logger.info(f"Persisted Product Master metadata: {meta_file}")
        return meta_file

