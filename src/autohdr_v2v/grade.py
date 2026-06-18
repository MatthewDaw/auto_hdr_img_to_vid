"""U6. Gemini grading stage.

Grade each slotted photo toward the reference look before motion is applied.

Grading is a single, stateless ``google-genai`` call per photo (model
``gemini-2.5-flash-image``) with ``response_modalities=["TEXT","IMAGE"]``.
"Stateless" means no conversational chain / no drift between photos -- not
bit-determinism: output still varies per call. A cheap post-grade sanity check
(``luma_chroma_within``) guards against gross failures (mean luminance/chroma
far from the grade reference) by surfacing a warning, not a hard failure.

``google.genai`` and Pillow are imported lazily inside functions so the module
imports (and most tests run) without those packages installed.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

MODEL = "gemini-2.5-flash-image"


class GradeError(RuntimeError):
    """Raised when grading a photo fails. A photo is never silently dropped."""


def _build_client():
    """Construct a google-genai client from the GOOGLE_API_KEY env var.

    Lazy-imports google.genai so the dependency is only required at call time.
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise GradeError(
            "GOOGLE_API_KEY is not set; cannot construct a Gemini client. "
            "Set the env var or inject a client via the `client=` argument."
        )
    try:
        from google import genai  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on env
        raise GradeError(
            "google-genai is not installed; run `uv pip install google-genai` "
            "or inject a client via the `client=` argument."
        ) from exc
    return genai.Client(api_key=api_key)


def _load_image_part(path: str | Path):
    """Load an image file into a google-genai Part (lazy import of types)."""
    from google.genai import types  # type: ignore

    path = Path(path)
    data = path.read_bytes()
    mime = _mime_for(path)
    return types.Part.from_bytes(data=data, mime_type=mime)


def _mime_for(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext, "image/png")


def _require_image_modality(response_modalities) -> None:
    """Guard against the common setup bug of omitting IMAGE from the modalities.

    Without IMAGE the model returns only text and grading silently no-ops, so
    this is treated as a programming/setup error, not a recoverable condition.
    """
    if not response_modalities or "IMAGE" not in response_modalities:
        raise GradeError(
            "response_modalities must include 'IMAGE' for image output; "
            f"got {response_modalities!r}. This is a setup bug."
        )


def _extract_image_bytes(response) -> bytes:
    """Pull the first inline_data image payload out of a generate_content response.

    Raises GradeError with a clear message if no image part is present, so a
    text-only or empty response never silently produces a zero-byte file.
    """
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline is not None and getattr(inline, "data", None):
                return inline.data
    raise GradeError(
        "Gemini response contained no inline image data. "
        "Check that response_modalities includes IMAGE and the model is "
        f"{MODEL!r} (image-output capable)."
    )


def grade_photo(
    photo_path: str | Path,
    out_path: str | Path,
    *,
    grade_prompt: str,
    grade_ref_path: str | Path | None = None,
    client=None,
) -> str:
    """Grade a single photo toward the reference look and write the result.

    Args:
        photo_path: source photo to grade.
        out_path: where the graded image is written.
        grade_prompt: text encoding the reference grade intent.
        grade_ref_path: optional grade-reference image to condition the look.
        client: optional injected google-genai client (for tests). When None,
            a client is constructed from GOOGLE_API_KEY.

    Returns:
        The out_path (as a str).

    Raises:
        GradeError: on a missing image part, an API error, or a setup bug
            (IMAGE modality not requested). A photo is never silently dropped.
    """
    # Lazy import: types is needed for config + image parts.
    try:
        from google.genai import types  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on env
        raise GradeError(
            "google-genai is not installed; run `uv pip install google-genai` "
            "or inject a client and config-free path via tests."
        ) from exc

    if client is None:
        client = _build_client()

    response_modalities = ["TEXT", "IMAGE"]
    # Guard against the common setup bug: forgetting IMAGE means the model only
    # ever returns text and grading silently no-ops.
    _require_image_modality(response_modalities)

    config = types.GenerateContentConfig(response_modalities=response_modalities)

    contents = [grade_prompt, _load_image_part(photo_path)]
    if grade_ref_path is not None:
        contents.append(_load_image_part(grade_ref_path))

    try:
        response = client.models.generate_content(
            model=MODEL,
            config=config,
            contents=contents,
        )
    except GradeError:
        raise
    except Exception as exc:  # surface clearly; never swallow
        raise GradeError(
            f"Gemini grading call failed for {photo_path}: {exc}"
        ) from exc

    img_bytes = _extract_image_bytes(response)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(img_bytes)

    # Cheap post-grade sanity check against the grade reference, if available.
    ref = grade_ref_path
    if ref is not None:
        try:
            if not luma_chroma_within(img_bytes, ref):
                warnings.warn(
                    f"Graded image {out_path} is a luminance/chroma outlier vs "
                    f"grade reference {ref}; grade may have failed.",
                    stacklevel=2,
                )
        except Exception as exc:  # sanity check must never break the pipeline
            warnings.warn(
                f"Post-grade sanity check skipped ({exc}).",
                stacklevel=2,
            )

    return str(out_path)


def _mean_luma_chroma(img_bytes_or_path) -> tuple[float, float, float]:
    """Return (mean luma, mean Cb-ish, mean Cr-ish) for an image.

    Pillow is imported lazily. Accepts raw image bytes or a path.
    """
    import io

    from PIL import Image  # type: ignore

    if isinstance(img_bytes_or_path, (str, Path)):
        img = Image.open(img_bytes_or_path)
    else:
        img = Image.open(io.BytesIO(img_bytes_or_path))

    ycbcr = img.convert("YCbCr")
    # Image.split() -> per-channel; use the per-band mean from the histogram.
    from PIL import ImageStat  # type: ignore

    stat = ImageStat.Stat(ycbcr)
    y, cb, cr = stat.mean
    return float(y), float(cb), float(cr)


def luma_chroma_within(img_bytes_or_path, ref, sigma: float = 2.0) -> bool:
    """Cheap sanity check: is the image's mean luma/chroma close to the reference?

    Compares mean luminance and chroma of the graded image against the grade
    reference. Returns True when each channel's mean is within ``sigma`` * a
    tolerance band; False marks a gross outlier. Pure helper (no I/O beyond
    reading the two images); Pillow is lazy-imported in ``_mean_luma_chroma``.

    The band is a fixed fraction of the 0-255 channel range scaled by sigma --
    this is a coarse guard against gross failures (e.g. a blown-out or inverted
    grade), not a precise color-science metric.
    """
    iy, icb, icr = _mean_luma_chroma(img_bytes_or_path)
    ry, rcb, rcr = _mean_luma_chroma(ref)

    # Tolerance: roughly 12.5% of the 0-255 range per sigma. With sigma=2 this
    # is ~64 levels, generous enough that only gross failures trip it.
    band = sigma * (255.0 * 0.125)
    return (
        abs(iy - ry) <= band
        and abs(icb - rcb) <= band
        and abs(icr - rcr) <= band
    )
