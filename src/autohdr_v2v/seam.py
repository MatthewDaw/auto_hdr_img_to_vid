"""U9. Seam-matching stage.

Reconcile depth-warp and I2V clips so cuts don't reveal which engine produced
them. Every clip is normalized to a common resolution/aspect/fps (ffmpeg
scale+pad+fps), a shared `.cube` LUT is applied to all clips, and depth-warp
clips get a cheap motion-blur approximation as secondary polish.

The LUT is bootstrapped: until a real graded LUT exists, the stage runs on an
identity (pass-through) LUT. A missing LUT is treated as a logged warning, not a
hard failure. Motion character cannot be fully equalized here — seam invisibility
relies primarily on U11 sequencing clusters, not this stage.

The pure `*_cmd` helpers build the ffmpeg argv and are testable without ffmpeg
installed. The runner that actually invokes subprocess is guarded behind
`_run_ffmpeg` so tests can monkeypatch it; ffmpeg is never required for tests.
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Sequence

logger = logging.getLogger(__name__)

FFMPEG = "ffmpeg"


# --- pure command builders (no subprocess, no ffmpeg required) ---------------


def normalize_cmd(
    in_path: str, out_path: str, width: int, height: int, fps: int
) -> list[str]:
    """Build the ffmpeg argv to normalize a clip to a common spec.

    scale (preserving aspect, fit-inside) + pad (letterbox to exact WxH) + fps +
    a uniform pixel format. Pure: returns argv, runs nothing.
    """
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
        f"fps={fps},"
        f"format=yuv420p"
    )
    return [
        FFMPEG,
        "-y",
        "-i",
        in_path,
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-an",
        out_path,
    ]


def lut_cmd(in_path: str, out_path: str, lut_path: str) -> list[str]:
    """Build the ffmpeg argv to apply a 3D LUT (`lut3d`) to a clip.

    `lut_path` must be a real, present `.cube` file; callers handle the
    None/missing pass-through case (see `apply_lut`). Pure: returns argv.
    """
    return [
        FFMPEG,
        "-y",
        "-i",
        in_path,
        "-vf",
        f"lut3d=file={lut_path}",
        "-c:v",
        "libx264",
        "-an",
        out_path,
    ]


def motion_blur_cmd(in_path: str, out_path: str) -> list[str]:
    """Build the ffmpeg argv for the motion-blur approximation.

    `minterpolate` synthesizes intermediate motion vectors and `tblend` averages
    adjacent frames to fake the per-pixel blur a depth-warp clip lacks. Pure.
    """
    vf = (
        "minterpolate=mi_mode=mci:mc_mode=aobmc:me_mode=bidir,"
        "tblend=all_mode=average,"
        "framestep=2"
    )
    return [
        FFMPEG,
        "-y",
        "-i",
        in_path,
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-an",
        out_path,
    ]


# --- guarded subprocess runner (monkeypatchable in tests) --------------------


def _run_ffmpeg(cmd: Sequence[str]) -> None:
    """Invoke ffmpeg. Wrapped so tests can monkeypatch this single seam.

    Tests never need ffmpeg installed — they replace this function.
    """
    subprocess.run(list(cmd), check=True)


# --- stages ------------------------------------------------------------------


def normalize_clip(
    in_path: str, out_path: str, *, width: int, height: int, fps: int
) -> str:
    """Normalize a clip to the common resolution/aspect/fps. Returns out_path."""
    _run_ffmpeg(normalize_cmd(in_path, out_path, width, height, fps))
    return out_path


def apply_lut(in_path: str, out_path: str, lut_path: str | None) -> str:
    """Apply the shared LUT to a clip.

    Defaults to a pass-through (with a logged WARNING) when `lut_path` is None or
    points at a file that does not exist, so the stage is exercisable before a
    real graded LUT is produced. A missing LUT is never a hard failure.
    Returns out_path.
    """
    if lut_path is None:
        logger.warning(
            "No LUT supplied for %s; passing through with identity grade.", in_path
        )
        _run_ffmpeg(normalize_cmd_passthrough(in_path, out_path))
        return out_path
    if not os.path.exists(lut_path):
        logger.warning(
            "LUT %r not found; passing %s through with identity grade.",
            lut_path,
            in_path,
        )
        _run_ffmpeg(normalize_cmd_passthrough(in_path, out_path))
        return out_path
    _run_ffmpeg(lut_cmd(in_path, out_path, lut_path))
    return out_path


def normalize_cmd_passthrough(in_path: str, out_path: str) -> list[str]:
    """Build the ffmpeg argv for a stream-copy pass-through (no re-encode)."""
    return [FFMPEG, "-y", "-i", in_path, "-c", "copy", out_path]


def add_motion_blur(in_path: str, out_path: str) -> str:
    """Apply the motion-blur approximation to a (depth-warp) clip. Returns path."""
    _run_ffmpeg(motion_blur_cmd(in_path, out_path))
    return out_path


def seam_match(
    clip_path: str,
    out_path: str,
    *,
    width: int,
    height: int,
    fps: int,
    lut_path: str | None = None,
    motion_blur: bool = False,
) -> str:
    """Reconcile one clip: normalize -> (optional motion blur) -> LUT.

    Intermediate artifacts are written alongside `out_path`. Returns out_path.
    """
    root, ext = os.path.splitext(out_path)
    normalized = f"{root}.norm{ext}"
    normalize_clip(clip_path, normalized, width=width, height=height, fps=fps)

    lut_input = normalized
    if motion_blur:
        blurred = f"{root}.blur{ext}"
        add_motion_blur(normalized, blurred)
        lut_input = blurred

    apply_lut(lut_input, out_path, lut_path)
    return out_path
