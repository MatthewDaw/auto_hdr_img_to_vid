"""U7. Depth-warp (2.5D) render engine.

Synthesizes smooth camera motion from a single still via depth-based
reprojection. Depth comes from Depth Anything V2 (``transformers``); the warp
is a numpy/OpenCV **backward-mapping** loop: for each destination pixel we ask
"where does this come from" in the source image (``cv2.remap`` on
depth-scaled source-lookup coordinates), then dilate the trailing-edge
disocclusion mask and inpaint the holes (``cv2.INPAINT_TELEA``). This is
deliberately *not* forward-splatting (see the depth-warp Key Technical
Decision): backward-mapping is the correct, simpler fit for the capped 2-5%
parallax range.

Camera-path parameters live in this module, keyed by movement type. The heavy
libraries (torch / transformers / cv2) are imported lazily inside methods so
this module — and the pure helpers below — import cleanly without them.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from ..stylespec import Shot

# Fixed output frame rate for every depth-warp clip.
FPS = 24

# Parallax cap as a fraction of image width. Beyond ~8% the disocclusion holes
# outgrow what inpainting can plausibly fill, so we stay in the 2-5% band.
DEFAULT_PARALLAX_CAP = 0.05


# How each named movement drives the camera path:
#   axis: which way translation accumulates ("x" horizontal, "y" vertical).
#   direction: sign of the translation sweep.
#   end_scale: scale at t == 1 (1.0 == no zoom).
@dataclass(frozen=True)
class _PathSpec:
    axis: str          # "x" or "y"
    direction: float   # +1 / -1 / 0
    end_scale: float   # scale at t == 1


_MOVEMENT_PATHS: dict[str, _PathSpec] = {
    # Dolly / push move toward or away from the subject -> dominated by zoom.
    "dolly_in": _PathSpec(axis="x", direction=0.0, end_scale=1.12),
    "push_in": _PathSpec(axis="x", direction=0.0, end_scale=1.10),
    "dolly_out": _PathSpec(axis="x", direction=0.0, end_scale=1 / 1.12),
    # Truck slides the camera sideways -> horizontal translation.
    "truck_left": _PathSpec(axis="x", direction=-1.0, end_scale=1.0),
    "truck_right": _PathSpec(axis="x", direction=+1.0, end_scale=1.0),
    # Crane moves vertically -> vertical translation.
    "crane_up": _PathSpec(axis="y", direction=-1.0, end_scale=1.0),
    "crane_down": _PathSpec(axis="y", direction=+1.0, end_scale=1.0),
    # Slow pan: gentle horizontal drift.
    "slow_pan": _PathSpec(axis="x", direction=+1.0, end_scale=1.0),
}


class DepthWarpError(RuntimeError):
    """Raised when the depth-warp engine cannot produce a clip."""


# --------------------------------------------------------------------------- #
# Pure helpers (no heavy deps — fully unit-testable).
# --------------------------------------------------------------------------- #
def clamp_translation(tx: float, cap: float = DEFAULT_PARALLAX_CAP) -> float:
    """Clamp a normalized translation ``tx`` to ``[-cap, +cap]``.

    ``tx`` and ``cap`` are fractions of image width. The cap is the parallax
    budget; this guarantees no frame ever asks for more displacement than the
    configured limit, regardless of the path math.
    """
    cap = abs(cap)
    if tx > cap:
        return cap
    if tx < -cap:
        return -cap
    return tx


def camera_path(
    movement_type: str,
    n_frames: int,
    cap: float = DEFAULT_PARALLAX_CAP,
) -> list[tuple[float, float]]:
    """Return ``n_frames`` ``(tx, scale)`` samples for a movement.

    ``tx`` is the normalized translation (fraction of width, already clamped to
    ``cap``). ``scale`` is the zoom factor for the frame (1.0 == none).

    The sweep uses a smoothstep ease so motion accelerates and decelerates
    rather than snapping, which is what keeps the result reading as a real
    camera move. Raises :class:`DepthWarpError` for unknown movements.
    """
    if movement_type not in _MOVEMENT_PATHS:
        raise DepthWarpError(
            f"Unknown movement_type for depth-warp: {movement_type!r}. "
            f"Known: {sorted(_MOVEMENT_PATHS)}"
        )
    if n_frames < 1:
        raise DepthWarpError(f"n_frames must be >= 1, got {n_frames}.")

    spec = _MOVEMENT_PATHS[movement_type]
    cap = abs(cap)

    out: list[tuple[float, float]] = []
    for i in range(n_frames):
        # Normalized progress 0..1 (single frame -> 0.0).
        t = 0.0 if n_frames == 1 else i / (n_frames - 1)
        eased = _smoothstep(t)

        # Translation sweeps from 0 to direction*cap across the move.
        tx = clamp_translation(spec.direction * cap * eased, cap)

        # Scale eases from 1.0 to end_scale.
        scale = 1.0 + (spec.end_scale - 1.0) * eased

        out.append((tx, scale))
    return out


def _smoothstep(t: float) -> float:
    """Classic smoothstep ease (3t^2 - 2t^3), clamped to [0, 1]."""
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def image_hash(path: str) -> str:
    """Stable content hash of an image file, for the depth-map disk cache."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def near_flat_gradient(depth, axis_strength: float = 0.15):
    """Inject a synthetic depth gradient on near-flat regions (e.g. walls).

    A flat wall has near-constant estimated depth, so it parallaxes uniformly
    and smears instead of moving. We blend a gentle top-to-bottom gradient into
    the depth wherever overall variance is low, giving those regions something
    to parallax against. Pure numpy; ``depth`` is a 2-D float array in [0, 1].
    """
    import numpy as np

    depth = np.asarray(depth, dtype=np.float32)
    if depth.size == 0:
        return depth
    h, w = depth.shape[:2]
    if h == 0 or w == 0:
        return depth

    # A wall is near-flat if its overall variance is tiny.
    flatness = float(depth.var())
    # Map variance -> blend weight: very flat -> full gradient, textured -> none.
    weight = max(0.0, min(1.0, (0.01 - flatness) / 0.01))
    if weight <= 0.0:
        return depth

    grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    grad = np.repeat(grad, w, axis=1)
    blended = (1.0 - weight * axis_strength) * depth + (weight * axis_strength) * grad
    return blended.astype(np.float32)


# --------------------------------------------------------------------------- #
# Renderer.
# --------------------------------------------------------------------------- #
class DepthWarpRenderer:
    """Deterministic 2.5D depth-warp renderer (satisfies the Renderer protocol)."""

    def __init__(
        self,
        out_dir: str = "out/depth_warp",
        cache_dir: str = "out/depth_cache",
        *,
        model: str = "depth-anything/Depth-Anything-V2-Small-hf",
        parallax_cap: float = DEFAULT_PARALLAX_CAP,
        fps: int = FPS,
        depth_blur_frac: float = 0.0,
    ) -> None:
        self.out_dir = out_dir
        self.cache_dir = cache_dir
        self.model = model
        self.parallax_cap = parallax_cap
        self.fps = fps
        # Optional depth smoothing (fraction of width). Off by default: it
        # softens tearing at depth edges but *bends* thin rigid structures
        # (table legs) on lateral moves, which usually looks worse. The real
        # mitigation for thin-foreground content is an axial move (dolly/push),
        # which doesn't shear verticals; the movement router should prefer that.
        self.depth_blur_frac = depth_blur_frac
        self._depth_pipeline = None  # lazily constructed

    # -- depth estimation -------------------------------------------------- #
    def _estimate_depth(self, image_path: str):
        """Return a gamma-compressed, [0,1]-normalized depth map for an image.

        Caches the raw normalized depth to disk keyed by image content hash so
        repeated renders of the same still skip the (slow) model call.
        """
        import numpy as np

        os.makedirs(self.cache_dir, exist_ok=True)
        cache_path = os.path.join(self.cache_dir, f"{image_hash(image_path)}.npy")

        if os.path.exists(cache_path):
            depth = np.load(cache_path)
        else:
            depth = self._run_depth_model(image_path)
            depth = self._normalize(depth)
            np.save(cache_path, depth)

        # Gamma-compress relative depth before using it as displacement so far
        # regions don't dominate the parallax (see Key Technical Decision).
        return np.asarray(depth, dtype=np.float32) ** 0.5

    def _run_depth_model(self, image_path: str):
        """Run Depth Anything V2 via transformers; returns a raw depth array."""
        import numpy as np
        from PIL import Image
        from transformers import pipeline

        if self._depth_pipeline is None:
            self._depth_pipeline = pipeline(task="depth-estimation", model=self.model)

        image = Image.open(image_path).convert("RGB")
        result = self._depth_pipeline(image)
        return np.asarray(result["depth"], dtype=np.float32)

    @staticmethod
    def _normalize(depth):
        import numpy as np

        depth = np.asarray(depth, dtype=np.float32)
        lo, hi = float(depth.min()), float(depth.max())
        if hi - lo < 1e-8:
            return np.zeros_like(depth)
        return (depth - lo) / (hi - lo)

    # -- glass / mirror masking ------------------------------------------- #
    @staticmethod
    def _glass_mask(image):
        """Mask glass/mirror/curtain regions where depth estimation fails.

        Simple, testable heuristic: very bright, low-saturation blown-out
        regions (windows, mirrors). Returned as a uint8 0/255 mask.
        """
        import cv2
        import numpy as np

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        return ((v > 235) & (s < 30)).astype(np.uint8) * 255

    # -- main entry point -------------------------------------------------- #
    def render_shot(self, shot: Shot, start_frame_path: str) -> str:
        """Render ``shot`` from ``start_frame_path``; returns the clip path."""
        if not os.path.exists(start_frame_path):
            raise DepthWarpError(f"Start frame not found: {start_frame_path!r}")

        import cv2
        import numpy as np

        image = cv2.imread(start_frame_path, cv2.IMREAD_COLOR)
        if image is None:
            raise DepthWarpError(
                f"Could not read start frame as an image: {start_frame_path!r}"
            )

        h, w = image.shape[:2]
        n_frames = max(1, int(round(shot.duration_s * self.fps)))

        depth = self._estimate_depth(start_frame_path)
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        depth = near_flat_gradient(depth)

        # Neutralize glass/mirror regions in the depth so they hold still.
        glass = self._glass_mask(image)
        depth = np.where(glass > 0, float(depth.mean()), depth).astype(np.float32)

        # Soften sharp depth discontinuities (e.g. thin furniture legs against a
        # far floor). A hard disparity jump makes backward-mapping smear/duplicate
        # the foreground edge; blurring the displacement field turns that tear
        # into a gentle, unnoticeable stretch. Kernel scales with image width.
        if self.depth_blur_frac > 0:
            k = max(3, int(w * self.depth_blur_frac) | 1)
            depth = cv2.GaussianBlur(depth, (k, k), 0)

        base_x, base_y = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        )

        path = camera_path(shot.movement_type, n_frames, cap=self.parallax_cap)

        os.makedirs(self.out_dir, exist_ok=True)
        clip_path = os.path.join(
            self.out_dir, f"{shot.room_type}_{shot.movement_type}.mp4"
        )
        writer = cv2.VideoWriter(
            clip_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
        )
        if not writer.isOpened():
            raise DepthWarpError(f"Could not open video writer for {clip_path!r}")

        try:
            for tx, scale in path:
                frame = self._warp_frame(image, depth, base_x, base_y, tx, scale, w, h)
                writer.write(frame)
        finally:
            writer.release()

        return clip_path

    @staticmethod
    def _warp_frame(image, depth, base_x, base_y, tx, scale, w, h):
        """Backward-map one frame: sample the source per destination pixel."""
        import cv2
        import numpy as np

        # Depth-scaled horizontal displacement (pixels). Backward map: each
        # destination samples a source location offset by the parallax.
        disp = depth * tx * w

        # Zoom about the image center by sampling a scaled neighborhood.
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        mapx = (base_x - cx) / scale + cx - disp
        mapy = (base_y - cy) / scale + cy

        warped = cv2.remap(
            image,
            mapx.astype(np.float32),
            mapy.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        # Disocclusion holes: destination pixels that sampled outside the
        # source frame. Dilate the trailing edge before inpainting.
        out_of_bounds = (
            (mapx < 0) | (mapx > w - 1) | (mapy < 0) | (mapy > h - 1)
        ).astype(np.uint8) * 255
        kernel = np.ones((5, 5), np.uint8)
        holes = cv2.dilate(out_of_bounds, kernel, iterations=1)

        if holes.any():
            warped = cv2.inpaint(warped, holes, 3, cv2.INPAINT_TELEA)
        return warped
