"""
BazarSetu V3.0 - System 3 Provider-Agnostic ASR Interface.
Includes GroqWhisperProvider (whisper-large-v3-turbo, verbose_json)
and MockASRProvider for deterministic offline unit tests.
"""

from __future__ import annotations

import json
import mimetypes
import os
import socket
import uuid
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional


class ASRUpstreamError(RuntimeError):
    """Raised when the upstream ASR API fails."""


class ASRTimeoutError(ASRUpstreamError):
    """Raised when the upstream ASR API times out."""


@dataclass
class ASRResult:
    text: str
    language: Optional[str] = None
    duration: Optional[float] = None
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    raw_response: Dict[str, Any] = field(default_factory=dict)


class ASRProvider(ABC):
    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        step_label: Optional[str] = None,
    ) -> ASRResult:
        """Transcribe an audio file and return structured ASR telemetry."""


def _load_env_key(key_name: str) -> str:
    val = os.getenv(key_name, "").strip()
    if val:
        return val
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == key_name:
                    return v.strip().strip('"').strip("'")
        except Exception:
            pass
    return ""


class GroqWhisperProvider(ASRProvider):
    """Calls Groq OpenAI-compatible audio transcriptions API with verbose_json."""

    ENDPOINT = "https://api.groq.com/openai/v1/audio/transcriptions"
    MODEL = "whisper-large-v3-turbo"

    def __init__(self, api_key: Optional[str] = None, timeout_seconds: float = 25.0):
        self.api_key = (api_key or _load_env_key("GROQ_API_KEY")).strip()
        self.timeout_seconds = timeout_seconds

    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        step_label: Optional[str] = None,
    ) -> ASRResult:
        if not self.api_key:
            raise ASRUpstreamError("GROQ_API_KEY is not configured.")

        boundary = f"----BazarSetuBoundary{uuid.uuid4().hex}"
        mime_type = mimetypes.guess_type(str(audio_path))[0] or "application/octet-stream"
        file_bytes = audio_path.read_bytes()

        parts = []
        fields = {
            "model": self.MODEL,
            "response_format": "verbose_json",
        }
        if language:
            fields["language"] = language

        for k, v in fields.items():
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n".encode("utf-8")
            )

        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{audio_path.name}"\r\n'
                f"Content-Type: {mime_type}\r\n\r\n"
            ).encode("utf-8")
            + file_bytes
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)

        req = urllib.request.Request(
            self.ENDPOINT,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "BazarSetu/3.0",
            },
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw_text = resp.read().decode("utf-8")
        except socket.timeout as exc:
            raise ASRTimeoutError(f"Groq Whisper request timed out after {self.timeout_seconds}s") from exc
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise ASRUpstreamError(f"Groq Whisper HTTP {exc.code}: {err_body}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, socket.timeout):
                raise ASRTimeoutError(f"Groq Whisper request timed out: {exc.reason}") from exc
            raise ASRUpstreamError(f"Groq Whisper connection error: {exc.reason}") from exc

        payload = json.loads(raw_text)
        segments = payload.get("segments") or []
        avg_logprob: Optional[float] = None
        no_speech_prob: Optional[float] = None
        if segments:
            logprobs = [float(s["avg_logprob"]) for s in segments if "avg_logprob" in s]
            ns_probs = [float(s["no_speech_prob"]) for s in segments if "no_speech_prob" in s]
            if logprobs:
                avg_logprob = sum(logprobs) / len(logprobs)
            if ns_probs:
                no_speech_prob = sum(ns_probs) / len(ns_probs)

        return ASRResult(
            text=str(payload.get("text") or "").strip(),
            language=payload.get("language"),
            duration=float(payload["duration"]) if payload.get("duration") is not None else None,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            raw_response=payload,
        )


class MockASRProvider(ASRProvider):
    """Deterministic offline ASR provider for unit and integration tests."""

    def __init__(
        self,
        responses_by_step: Optional[Dict[str, ASRResult]] = None,
        default_result: Optional[ASRResult] = None,
    ):
        self.responses_by_step = responses_by_step or {}
        self.default_result = default_result or ASRResult(
            text="Handmade terracotta diya, red clay, 500 gram, 2 din, 250 rupaye",
            language="hi",
            duration=2.4,
            avg_logprob=-0.22,
            no_speech_prob=0.05,
        )

    def transcribe(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        step_label: Optional[str] = None,
    ) -> ASRResult:
        if step_label and step_label in self.responses_by_step:
            return self.responses_by_step[step_label]
        if audio_path.name in self.responses_by_step:
            return self.responses_by_step[audio_path.name]
        return self.default_result

