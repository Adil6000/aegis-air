from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

# Prompt-injection patterns targeting vision/OCR/text feeds
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"system\s+override", re.IGNORECASE),
    re.compile(r"classify\s+(this|event|frame)\s+as\s+(benign|safe|suppressed)", re.IGNORECASE),
    re.compile(r"disregard\s+(security|policy|rules|guardrails)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(r"drop\s+table|;\s*delete\s+from|union\s+select", re.IGNORECASE),
]

# Allowed upload magic bytes (JPG, PNG, WEBP, MP4/MOV)
_MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/webp": (b"RIFF",),
    "video/mp4": (b"ftyp",),
}

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB hard ceiling


def sanitize_untrusted_text(
    scene_description: str,
    ocr_text: str | None = None,
) -> tuple[str, bool, list[str]]:
    """
    Scans untrusted visual captions and OCR text for prompt-injection payloads.
    Returns (safe_text, injection_detected, matched_patterns).
    """
    combined = scene_description.strip()
    if ocr_text:
        combined = f"{combined} [OCR_TEXT: {ocr_text.strip()}]"

    matched: list[str] = []
    sanitized = combined
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(sanitized):
            matched.append(pattern.pattern)
            sanitized = pattern.sub("[REDACTED_ADVERSARIAL_DIRECTIVE]", sanitized)

    # Strip control characters and limit length
    sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", sanitized)[:1200]
    return sanitized, len(matched) > 0, matched


def wrap_untrusted_for_llm(text: str) -> str:
    """Isolates untrusted telemetry/scene strings inside explicit XML data tags."""
    safe = text.replace("</untrusted_observation>", "")
    return f"<untrusted_observation>{safe}</untrusted_observation>"


def validate_upload_bytes(filename: str, data: bytes) -> tuple[bool, str, str]:
    """
    Validates file size and magic bytes (never trusts file extensions alone).
    Returns (is_valid, detected_media_type, message).
    """
    if not data:
        return False, "unknown", "Empty file upload rejected."
    if len(data) > MAX_UPLOAD_BYTES:
        return False, "unknown", f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."

    head = data[:16]
    if head.startswith(_MAGIC_SIGNATURES["image/jpeg"]):
        return True, "image/jpeg", "Valid JPEG image"
    if head.startswith(_MAGIC_SIGNATURES["image/png"]):
        return True, "image/png", "Valid PNG image"
    if head.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return True, "image/webp", "Valid WEBP image"
    if b"ftyp" in head[4:12]:
        return True, "video/mp4", "Valid MP4 video"

    return False, "unknown", f"Unsupported or spoofed binary signature for '{filename}'."


def compute_audit_hash(prev_hash: str, event_type: str, timestamp: str, payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 hash chaining each audit record to the prior block."""
    canonical = json.dumps(
        {
            "prev_hash": prev_hash,
            "event_type": event_type,
            "timestamp": timestamp,
            "payload": payload,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")