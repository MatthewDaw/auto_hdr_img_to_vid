"""U8. fal.ai/Kling image-to-video (I2V) hero-shot engine.

Generates hero-shot clips for occlusion/organic movements (orbit, reveal,
fire_water, sky_hyperlapse) via fal.ai's Kling v2.1 image-to-video model.

Camera control on Kling v2.1 is **prompt-only** — there is no structured
camera-path API, so motion fidelity is best-effort and driven entirely by the
per-movement prompt templates below. The 2.5D depth-warp engine (U7) owns the
deterministic linear moves; this engine owns the ones that need genuine
parallax-occlusion or organic motion.

`fal_client` and `requests` are heavy, network-coupled dependencies, so they are
**lazy-imported inside methods**. A `client` module/object may be injected for
tests; the default is the real `fal_client`.
"""

from __future__ import annotations

import time
from pathlib import Path

from ..stylespec import Shot

# fal.ai Kling v2.1 image-to-video endpoint.
DEFAULT_MODEL = "fal-ai/kling-video/v2.1/pro/image-to-video"

# Shared negative prompt — steers Kling away from the AI-video tells we never want.
NEGATIVE_PROMPT = "blur, distort, shaky"

# Per-movement camera-control prompt templates. Kling v2.1 camera control is
# prompt-only, so these phrasings *are* the camera rig. Keyed by movement type;
# only the I2V-routed movements are present (see movements.py).
PROMPT_TEMPLATES: dict[str, str] = {
    "orbit": (
        "Slow cinematic orbit around the subject, camera arcs smoothly to one "
        "side revealing depth and parallax, stable tripod-grade motion, "
        "photorealistic real-estate cinematography."
    ),
    "reveal": (
        "Cinematic reveal shot, the camera pushes forward past a foreground "
        "element to disclose the space behind it, smooth occlusion and "
        "parallax, photorealistic real-estate cinematography."
    ),
    "fire_water": (
        "Static cinematic frame with organic motion only: flames flicker and "
        "water ripples naturally, the camera holds steady, photorealistic "
        "ambient detail."
    ),
    "sky_hyperlapse": (
        "Exterior hyperlapse, clouds and sky stream across the frame while the "
        "camera glides forward smoothly, time-lapse motion, photorealistic "
        "architectural cinematography."
    ),
}

# Polling configuration for the async fal job.
_POLL_INTERVAL_S = 5.0
_POLL_TIMEOUT_S = 900.0  # Kling Pro can queue + render well past 10 min under load


class I2VRenderError(RuntimeError):
    """Raised on any I2V failure so the router (U5) can fall back to depth-warp."""


def _kling_duration(duration_s: float) -> str:
    """Snap a shot duration to a Kling-accepted value ('5' or '10').

    Kling v2.1 only accepts these two clip lengths. The generated clip is
    trimmed to the actual beat-grid slot during assembly, so picking the
    nearest valid length (>= the request when close) is safe.
    """
    return "5" if duration_s <= 7.5 else "10"


def prompt_for(movement_type: str) -> str:
    """Return the camera-control prompt template for an I2V movement type.

    Raises I2VRenderError naming the bad value if the movement is not an
    I2V-handled movement.
    """
    try:
        return PROMPT_TEMPLATES[movement_type]
    except KeyError as exc:
        raise I2VRenderError(
            f"No I2V prompt template for movement_type {movement_type!r}. "
            f"Known I2V movements: {sorted(PROMPT_TEMPLATES)}"
        ) from exc


class FalKlingRenderer:
    """I2V hero-shot renderer backed by fal.ai/Kling v2.1.

    Satisfies the Renderer protocol (render_shot). On any API failure or timeout
    it raises I2VRenderError so the U5 router can fall back to the depth-warp
    engine and still produce a complete (degraded) video.
    """

    def __init__(
        self,
        *,
        client: object | None = None,
        model: str = DEFAULT_MODEL,
        aspect_ratio: str = "16:9",
        out_dir: str | Path = "out/i2v",
        poll_interval_s: float = _POLL_INTERVAL_S,
        poll_timeout_s: float = _POLL_TIMEOUT_S,
    ) -> None:
        # `client` is an injected fal-client-shaped module/object for tests;
        # None means use the real fal_client (lazy-imported when first needed).
        self._client = client
        self._model = model
        self._aspect_ratio = aspect_ratio
        self._out_dir = Path(out_dir)
        self._poll_interval_s = poll_interval_s
        self._poll_timeout_s = poll_timeout_s

    def _fal(self) -> object:
        """Resolve the fal client: injected one, else lazy-import the real one."""
        if self._client is not None:
            return self._client
        try:
            import fal_client  # noqa: PLC0415  (lazy import is intentional)
        except ImportError as exc:  # pragma: no cover - exercised only without dep
            raise I2VRenderError(
                "fal_client is not installed; cannot run the I2V engine."
            ) from exc
        return fal_client

    def render_shot(self, shot: Shot, start_frame_path: str) -> str:
        """Render one I2V hero shot from a graded start frame.

        Uploads the start frame, submits the job, polls until COMPLETED, and
        downloads the resulting clip. Returns the local clip path. Raises
        I2VRenderError on any failure or timeout.
        """
        fal = self._fal()
        prompt = prompt_for(shot.movement_type)

        try:
            # 1. Upload the local start frame to a public URL fal can read.
            image_url = fal.upload_file(start_frame_path)

            # 2. Submit the async job with the prompt-only camera control plus
            #    duration / aspect_ratio / negative prompt.
            arguments = {
                "image_url": image_url,
                "prompt": prompt,
                "duration": _kling_duration(shot.duration_s),
                "aspect_ratio": self._aspect_ratio,
                "negative_prompt": NEGATIVE_PROMPT,
            }
            handle = fal.submit(self._model, arguments=arguments)

            # 3. Poll until the job reaches COMPLETED (or time out).
            self._poll_until_complete(handle)

            # 4. Fetch the result and resolve the clip URL.
            result = handle.get()
            clip_url = _clip_url_from_result(result)

            # 5. Download the clip to disk.
            return self._download(clip_url, shot)
        except I2VRenderError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize every failure
            raise I2VRenderError(
                f"I2V render failed for movement {shot.movement_type!r}: {exc}"
            ) from exc

    def _poll_until_complete(self, handle: object) -> None:
        """Poll handle.status() until COMPLETED, raising on timeout/failure."""
        deadline = time.monotonic() + self._poll_timeout_s
        while True:
            status = handle.status()
            name = _status_name(status)
            if name == "COMPLETED":
                return
            if name in ("FAILED", "ERROR", "CANCELED"):
                raise I2VRenderError(f"I2V job ended in status {name!r}.")
            if time.monotonic() >= deadline:
                raise I2VRenderError(
                    f"I2V job timed out after {self._poll_timeout_s:.0f}s "
                    f"(last status {name!r})."
                )
            time.sleep(self._poll_interval_s)

    def _download(self, clip_url: str, shot: Shot) -> str:
        """Download the finished clip to out_dir and return its path."""
        import requests  # noqa: PLC0415  (lazy import is intentional)

        self._out_dir.mkdir(parents=True, exist_ok=True)
        dest = self._out_dir / f"{shot.movement_type}_{abs(hash(clip_url)):x}.mp4"

        resp = requests.get(clip_url)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        return str(dest)


def _status_name(status: object) -> str:
    """Normalize a fal status to its uppercase name.

    fal_client returns status *dataclasses* (`Queued`, `InProgress`,
    `Completed`) that carry no ``.name``/``.status`` string, so the class name
    is the reliable signal. We still honor a string ``.name``/``.status`` first
    for enum-style or test-fake statuses.
    """
    for attr in ("name", "status"):
        value = getattr(status, attr, None)
        if isinstance(value, str):
            return value.upper()
    type_name = type(status).__name__
    if type_name in ("Completed", "InProgress", "Queued", "Failed"):
        return type_name.upper()
    return str(status).rsplit(".", 1)[-1].upper()


def _clip_url_from_result(result: object) -> str:
    """Extract the video URL from a fal result payload."""
    if isinstance(result, dict):
        video = result.get("video")
        if isinstance(video, dict) and video.get("url"):
            return str(video["url"])
        if isinstance(video, str) and video:
            return video
        if result.get("url"):
            return str(result["url"])
    raise I2VRenderError(f"I2V result has no video URL: {result!r}")
