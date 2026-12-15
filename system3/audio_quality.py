"""
BazarSetu V3.0 - System 3 Audio Quality Gate.
Validates file size (<25 MB), magic-byte headers, duration (>=0.5s),
silence (RMS dBFS), clipping, and post-ASR speech confidence.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from system3.schemas import AudioQualityReport

MAX_AUDIO_BYTES = 25 * 1024 * 1024
MIN_DURATION_SECONDS = 0.5
SILENCE_RMS_DBFS_THRESHOLD = -50.0
CLIPPING_SAMPLE_RATIO_THRESHOLD = 0.05
POST_ASR_NO_SPEECH_THRESHOLD = 0.85

SUPPORTED_EXTENSIONS = frozenset({".wav", ".m4a", ".ogg", ".mp3"})


def _step_prefix(step_label: Optional[str]) -> str:
    return f"[{step_label}] " if step_label else ""


def _check_magic_bytes(header: bytes, ext: str) -> bool:
    if ext == ".wav":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    if ext == ".ogg":
        return len(header) >= 4 and header[:4] == b"OggS"
    if ext == ".m4a":
        return len(header) >= 8 and header[4:8] == b"ftyp"
    if ext == ".mp3":
        if len(header) >= 3 and header[:3] == b"ID3":
            return True
        if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
            return True
        return False
    return False


def _analyze_pcm_samples(samples: np.ndarray, max_val: float, duration: float, mode: str, size: int, step_label: Optional[str]) -> AudioQualityReport:
    prefix = _step_prefix(step_label)
    if duration < MIN_DURATION_SECONDS:
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_TOO_SHORT",
            seller_message=f"{prefix}Recording is too short ({duration:.2f}s). Please speak for at least 1 second.",
            quality_gate_mode=mode,
            file_size_bytes=size,
            duration_seconds=round(duration, 3),
        )

    if samples.size == 0:
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_EMPTY",
            seller_message=f"{prefix}Audio contains no samples. Please record again.",
            quality_gate_mode=mode,
            file_size_bytes=size,
            duration_seconds=round(duration, 3),
        )

    norm = samples.astype(np.float64) / max_val
    rms = float(np.sqrt(np.mean(norm ** 2)))
    peak = float(np.max(np.abs(norm)))

    rms_dbfs = 20.0 * math.log10(max(rms, 1e-10))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-10))

    if rms_dbfs < SILENCE_RMS_DBFS_THRESHOLD:
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_SILENT",
            seller_message=f"{prefix}No voice detected (audio is silent). Please hold the mic closer and speak clearly.",
            quality_gate_mode=mode,
            file_size_bytes=size,
            duration_seconds=round(duration, 3),
            rms_dbfs=round(rms_dbfs, 2),
            peak_dbfs=round(peak_dbfs, 2),
        )

    clipped_ratio = float(np.mean(np.abs(norm) >= 0.99))
    if clipped_ratio >= CLIPPING_SAMPLE_RATIO_THRESHOLD:
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_CLIPPED",
            seller_message=f"{prefix}Audio is distorted/too loud. Please move the mic slightly away and speak again.",
            quality_gate_mode=mode,
            file_size_bytes=size,
            duration_seconds=round(duration, 3),
            rms_dbfs=round(rms_dbfs, 2),
            peak_dbfs=round(peak_dbfs, 2),
        )

    return AudioQualityReport(
        passed=True,
        quality_code="OK",
        seller_message=f"{prefix}Audio quality OK.",
        quality_gate_mode=mode,
        file_size_bytes=size,
        duration_seconds=round(duration, 3),
        rms_dbfs=round(rms_dbfs, 2),
        peak_dbfs=round(peak_dbfs, 2),
    )


def _inspect_wav(audio_path: Path, size: int, step_label: Optional[str]) -> AudioQualityReport:
    prefix = _step_prefix(step_label)
    try:
        with wave.open(str(audio_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            if framerate <= 0 or n_channels <= 0:
                return AudioQualityReport(
                    passed=False,
                    quality_code="AUDIO_CORRUPT",
                    seller_message=f"{prefix}Audio file header is invalid. Please record again.",
                    quality_gate_mode="wav_pcm",
                    file_size_bytes=size,
                )
            duration = n_frames / float(framerate)
            raw_frames = wf.readframes(n_frames)
    except Exception:
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_CORRUPT",
            seller_message=f"{prefix}Audio file is corrupted or unreadable. Please record again.",
            quality_gate_mode="wav_pcm",
            file_size_bytes=size,
        )

    if sampwidth == 1:
        samples = np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float64) - 128.0
        max_val = 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw_frames, dtype=np.int16)
        max_val = 32768.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw_frames, dtype=np.int32)
        max_val = 2147483648.0
    else:
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_CORRUPT",
            seller_message=f"{prefix}Unsupported WAV bit depth ({sampwidth * 8}-bit). Please record again.",
            quality_gate_mode="wav_pcm",
            file_size_bytes=size,
        )

    return _analyze_pcm_samples(samples, max_val, duration, "wav_pcm", size, step_label)


def _inspect_compressed_with_ffprobe(audio_path: Path, size: int, step_label: Optional[str]) -> Optional[AudioQualityReport]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    prefix = _step_prefix(step_label)
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return AudioQualityReport(
                passed=False,
                quality_code="AUDIO_CORRUPT",
                seller_message=f"{prefix}Compressed audio file is corrupted. Please record again.",
                quality_gate_mode="ffprobe_pcm",
                file_size_bytes=size,
            )
        info = json.loads(proc.stdout or "{}")
        dur_str = info.get("format", {}).get("duration")
        duration = float(dur_str) if dur_str is not None else None
        if duration is not None and duration < MIN_DURATION_SECONDS:
            return AudioQualityReport(
                passed=False,
                quality_code="AUDIO_TOO_SHORT",
                seller_message=f"{prefix}Recording is too short ({duration:.2f}s). Please speak for at least 1 second.",
                quality_gate_mode="ffprobe_pcm",
                file_size_bytes=size,
                duration_seconds=round(duration, 3),
            )
        return AudioQualityReport(
            passed=True,
            quality_code="OK",
            seller_message=f"{prefix}Compressed audio header and duration OK.",
            quality_gate_mode="ffprobe_pcm",
            file_size_bytes=size,
            duration_seconds=round(duration, 3) if duration is not None else None,
        )
    except Exception:
        return None


def check_pre_asr_quality(audio_path: Path, step_label: Optional[str] = None) -> AudioQualityReport:
    """Validate audio file before invoking ASR."""
    prefix = _step_prefix(step_label)
    if not audio_path.exists():
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_EMPTY",
            seller_message=f"{prefix}Audio file not found.",
            quality_gate_mode="header_only",
            file_size_bytes=0,
        )

    size = audio_path.stat().st_size
    if size <= 0:
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_EMPTY",
            seller_message=f"{prefix}Uploaded audio file is empty. Please record again.",
            quality_gate_mode="header_only",
            file_size_bytes=size,
        )

    if size >= MAX_AUDIO_BYTES:
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_TOO_LARGE",
            seller_message=f"{prefix}Audio file exceeds 25 MB limit. Please record a shorter clip.",
            quality_gate_mode="header_only",
            file_size_bytes=size,
        )

    ext = audio_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_UNSUPPORTED_FORMAT",
            seller_message=f"{prefix}Unsupported audio format '{ext}'. Please use WAV, M4A, OGG, or MP3.",
            quality_gate_mode="header_only",
            file_size_bytes=size,
        )

    with open(audio_path, "rb") as f:
        header = f.read(16)
    if not _check_magic_bytes(header, ext):
        return AudioQualityReport(
            passed=False,
            quality_code="AUDIO_CORRUPT",
            seller_message=f"{prefix}Audio file header does not match {ext} format. Please record again.",
            quality_gate_mode="header_only",
            file_size_bytes=size,
        )

    if ext == ".wav":
        return _inspect_wav(audio_path, size, step_label)

    ffprobe_report = _inspect_compressed_with_ffprobe(audio_path, size, step_label)
    if ffprobe_report is not None:
        return ffprobe_report

    return AudioQualityReport(
        passed=True,
        quality_code="OK",
        seller_message=f"{prefix}Compressed audio header OK; speech will be verified post-ASR.",
        quality_gate_mode="groq_post_asr",
        file_size_bytes=size,
    )


def check_post_asr_quality(
    base_report: AudioQualityReport,
    transcript_text: str,
    duration: Optional[float] = None,
    no_speech_prob: Optional[float] = None,
    step_label: Optional[str] = None,
) -> AudioQualityReport:
    """Validate ASR verbose_json telemetry after transcription."""
    prefix = _step_prefix(step_label)
    resolved_dur = base_report.duration_seconds if base_report.duration_seconds is not None else duration
    if resolved_dur is not None and resolved_dur < MIN_DURATION_SECONDS:
        return base_report.model_copy(
            update={
                "passed": False,
                "quality_code": "AUDIO_TOO_SHORT",
                "seller_message": f"{prefix}Recording is too short ({resolved_dur:.2f}s). Please speak for at least 1 second.",
                "duration_seconds": round(resolved_dur, 3),
            }
        )

    if (no_speech_prob is not None and no_speech_prob > POST_ASR_NO_SPEECH_THRESHOLD) or not transcript_text.strip():
        return base_report.model_copy(
            update={
                "passed": False,
                "quality_code": "AUDIO_NO_SPEECH",
                "seller_message": f"{prefix}Could not hear clear speech in the recording. Please speak clearly and try again.",
                "duration_seconds": round(resolved_dur, 3) if resolved_dur is not None else None,
            }
        )

    return base_report.model_copy(
        update={
            "duration_seconds": round(resolved_dur, 3) if resolved_dur is not None else None,
        }
    )

