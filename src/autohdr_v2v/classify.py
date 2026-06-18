"""U3. Room/subject classifier.

Classifies each input photo by room/subject type over a fixed label set,
returning the top label plus a confidence per photo. Uses a Gemini vision call
(google-genai) by default, but accepts an injected client for testing so the
pipeline can run without ever hitting the network.

The label set is kept aligned with StyleSpec ``room_type`` values so that U4
(slotting) can match classified photos onto the reel's ordered shots.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

# Fixed label set. Kept aligned with StyleSpec room_type values (U1).
ROOM_LABELS: tuple[str, ...] = (
    "exterior",
    "entry",
    "living",
    "kitchen",
    "dining",
    "primary_bed",
    "bath",
    "office",
    "detail",
    "aerial",
)

# Default model used for vision classification. The gemini-2.5-flash family is
# fast and cheap enough for per-photo classification.
DEFAULT_MODEL = "gemini-2.5-flash"

# Label used when the model response cannot be parsed into a known label.
_FALLBACK_LABEL = "detail"
_FALLBACK_CONFIDENCE = 0.1

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic"}

_PROMPT = (
    "Classify this real-estate / property photo into exactly one room or "
    "subject type from this fixed list: "
    + ", ".join(ROOM_LABELS)
    + ".\nRespond with ONLY a compact JSON object of the form "
    '{"room_type": "<one label from the list>", "confidence": <float 0..1>}. '
    "No prose, no code fences."
)


@dataclass(frozen=True)
class ClassResult:
    """The classification of a single photo.

    path: the image path that was classified.
    room_type: one label from ROOM_LABELS.
    confidence: model confidence in [0.0, 1.0].
    """

    path: str
    room_type: str
    confidence: float


def _make_default_client():
    """Construct a google-genai client from the environment.

    google.genai is imported lazily so that importing this module (and running
    its tests with an injected client) never requires the SDK to be installed.
    """
    from google import genai  # lazy import

    api_key = os.environ.get("GOOGLE_API_KEY")
    if api_key:
        return genai.Client(api_key=api_key)
    # Fall back to the SDK's own env resolution (e.g. GEMINI_API_KEY / ADC).
    return genai.Client()


def _extract_text(response) -> str:
    """Pull the best-effort text payload out of a genai response object."""
    text = getattr(response, "text", None)
    if text:
        return str(text)
    # Walk the candidates/parts structure as a fallback.
    candidates = getattr(response, "candidates", None) or []
    chunks: list[str] = []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            part_text = getattr(part, "text", None)
            if part_text:
                chunks.append(str(part_text))
    return "".join(chunks)


def parse_response(text: str) -> tuple[str, float]:
    """Parse a raw model response into a (label, confidence) pair.

    Tolerant of code fences and surrounding prose. Falls back to ``detail`` with
    a low confidence when no known label can be recovered.
    """
    if not text:
        return _FALLBACK_LABEL, _FALLBACK_CONFIDENCE

    label: str | None = None
    confidence: float | None = None

    # First try to find a JSON object anywhere in the text.
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
        except (ValueError, TypeError):
            data = None
        if isinstance(data, dict):
            raw_label = data.get("room_type") or data.get("label")
            if isinstance(raw_label, str):
                label = _coerce_label(raw_label)
            raw_conf = data.get("confidence")
            if isinstance(raw_conf, (int, float)):
                confidence = float(raw_conf)

    # Fall back to scanning the raw text for a known label token.
    if label is None:
        label = _coerce_label(text)

    if label is None:
        return _FALLBACK_LABEL, _FALLBACK_CONFIDENCE

    if confidence is None:
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))
    return label, confidence


def _coerce_label(text: str) -> str | None:
    """Return the first ROOM_LABELS value found in text, else None.

    Multi-word labels (e.g. ``primary_bed``) are checked before their shorter
    substrings so the most specific match wins.
    """
    lowered = text.lower()
    for label in sorted(ROOM_LABELS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(label)}\b", lowered):
            return label
    return None


def classify_photo(path: str | Path, *, client=None) -> ClassResult:
    """Classify a single photo into a ROOM_LABELS room type.

    A Gemini client may be injected via ``client`` for testing; otherwise one is
    constructed lazily from the environment. Any failure to parse the model
    response degrades gracefully to ``detail`` at low confidence rather than
    raising.
    """
    path = Path(path)
    if client is None:
        client = _make_default_client()

    image_bytes = path.read_bytes()
    mime_type = _mime_for(path)

    from google.genai import types  # lazy import; only when actually calling

    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            _PROMPT,
        ],
    )

    text = _extract_text(response)
    label, confidence = parse_response(text)
    return ClassResult(path=str(path), room_type=label, confidence=confidence)


def _mime_for(path: Path) -> str:
    suffix = path.suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".heic": "image/heic",
    }.get(suffix, "image/jpeg")


def is_image_file(path: str | Path) -> bool:
    """True if path looks like a supported image by extension."""
    return Path(path).suffix.lower() in _IMAGE_SUFFIXES


def classify_folder(folder: str | Path, *, client=None) -> list[ClassResult]:
    """Classify every image file in a directory.

    Returns one ClassResult per image file, sorted by filename for
    determinism. Non-image files are ignored.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    images = sorted(p for p in folder.iterdir() if p.is_file() and is_image_file(p))
    return [classify_photo(p, client=client) for p in images]
