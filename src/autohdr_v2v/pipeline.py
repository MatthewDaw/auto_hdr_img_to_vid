"""U12. End-to-end orchestrator and CLI.

Wires every stage into one command: a property photo folder plus a StyleSpec in,
a finished beat-synced video out, with no human in the loop.

    photos + StyleSpec
      -> classify (U3) -> slot (U4) -> grade (U6)
      -> render routed (U5 -> U7 depth-warp / U8 I2V)
      -> seam-match (U9) -> assemble to beat grid (U10/U11) -> mp4

Stage functions are referenced at module level so tests can monkeypatch them,
and the renderer `router` is injectable so the pipeline runs end-to-end with
mocked engines (no GPU, no API keys).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .assemble import assemble, reconcile_shot_count, transition_for
from .beatgrid import compute_beat_grid
from .classify import classify_folder
from .grade import grade_photo
from .render.base import MovementRouter
from .slotting import PhotoClassification, slot_photos
from .seam import seam_match
from .stylespec import StyleSpec, load_stylespec

# Default cinematic real-estate grade intent. The StyleSpec's grade_ref image
# (when present) conditions the look; this prose carries the reference intent.
DEFAULT_GRADE_PROMPT = (
    "Transform this photo into a cinematic editorial real-estate image with "
    "controlled directional shadows, balanced exposure, filmic window pulls, "
    "and natural white balance. Preserve all architectural and interior detail. "
    "Match the mood of the provided grade reference."
)

# Target output resolution per aspect ratio.
_RESOLUTIONS = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
}


def _resolution_for(aspect_ratio: str) -> tuple[int, int]:
    return _RESOLUTIONS.get(aspect_ratio, (1920, 1080))


def _slot_durations_for_shots(spec: StyleSpec, grid_durations: list[float]) -> list[float]:
    """Produce one duration per shot, anchored to the beat grid.

    Reconciles a beat grid that yields more/fewer slots than the StyleSpec has
    shots. Falls back to each shot's authored duration when the grid is empty.
    """
    n = spec.shot_count
    if not grid_durations:
        return [s.duration_s for s in spec.shots]
    plan = reconcile_shot_count(n, len(grid_durations))
    return [grid_durations[i] for i in plan]


def _build_router(*, i2v_available: bool) -> MovementRouter:
    """Construct the real render router (depth-warp default, optional I2V)."""
    from .render.depth_warp import DepthWarpRenderer

    depth = DepthWarpRenderer()
    i2v = None
    if i2v_available:
        from .render.i2v_fal import FalKlingRenderer

        i2v = FalKlingRenderer()
    return MovementRouter(depth, i2v, i2v_available=i2v_available)


def run_pipeline(
    photos_dir: str | Path,
    style_path: str | Path,
    out_path: str | Path,
    *,
    work_dir: str | Path | None = None,
    gemini_client=None,
    router: MovementRouter | None = None,
    i2v_available: bool | None = None,
    lut_path: str | None = None,
    crossfade_s: float = 0.0,
    log=print,
) -> str:
    """Run the full photo-to-video pipeline. Returns the output video path.

    Raises FileNotFoundError / StyleSpecError / ValueError on missing inputs so
    the run fails fast rather than producing a broken video.
    """
    photos_dir = Path(photos_dir)
    if not photos_dir.is_dir():
        raise FileNotFoundError(f"photos folder not found: {photos_dir}")

    spec = load_stylespec(style_path)  # raises on missing/invalid
    log(f"[1/6] StyleSpec '{spec.name}': {spec.shot_count} shots, song={spec.song_path}")

    work = Path(work_dir) if work_dir else Path(out_path).resolve().parent / "work"
    work.mkdir(parents=True, exist_ok=True)

    # 1) Classify photos (U3) and adapt to the slotting input type (U4).
    results = classify_folder(photos_dir, client=gemini_client)
    if not results:
        raise ValueError(f"no images found in {photos_dir}")
    classifications = [
        PhotoClassification(path=r.path, room_type=r.room_type, confidence=r.confidence)
        for r in results
    ]
    log(f"[2/6] classified {len(classifications)} photos")

    # 2) Slot photos onto the StyleSpec's ordered shots (U4).
    bindings = slot_photos(spec, classifications)
    log(f"[3/6] slotted {len(bindings)} shots")

    # 3) Grade each slotted photo (U6).
    graded: list[str] = []
    for i, b in enumerate(bindings):
        out_img = str(work / f"graded_{i:04d}.png")
        grade_ref = b.shot.grade_ref or spec.grade_ref
        graded.append(
            grade_photo(
                b.photo_path,
                out_img,
                grade_prompt=DEFAULT_GRADE_PROMPT,
                grade_ref_path=grade_ref,
                client=gemini_client,
            )
        )
    log(f"[4/6] graded {len(graded)} frames")

    # 4) Render each shot via its routed engine (U5/U7/U8).
    if router is None:
        if i2v_available is None:
            i2v_available = bool(os.environ.get("FAL_KEY"))
        router = _build_router(i2v_available=i2v_available)
    _check_cluster(spec, log)

    clips: list[str] = []
    for b, frame in zip(bindings, graded):
        clips.append(router.render(b.shot, frame))
    log(f"[5/6] rendered {len(clips)} clips")

    # 5) Seam-match every clip to a common spec (U9).
    width, height = _resolution_for(spec.aspect_ratio)
    seamed: list[str] = []
    for i, clip in enumerate(clips):
        seam_out = str(work / f"seam_{i:04d}.mp4")
        seamed.append(
            seam_match(
                clip,
                seam_out,
                width=width,
                height=height,
                fps=spec.fps,
                lut_path=lut_path,
            )
        )

    # 6) Beat grid (U10) + assemble to it and mux the song (U11).
    grid = compute_beat_grid(
        spec.song_path, beat_cut_every_n=spec.beat_cut_every_n, fps=spec.fps
    )
    durations = _slot_durations_for_shots(spec, grid.slot_durations)
    # Motion-matched transitions: each cut continues the outgoing shot's move.
    transitions = (
        [transition_for(b.shot.movement_type) for b in bindings[:-1]]
        if crossfade_s > 0
        else None
    )
    out = assemble(
        seamed,
        durations,
        spec.song_path,
        str(out_path),
        fps=spec.fps,
        crossfade_s=crossfade_s,
        transitions=transitions,
        work_dir=str(work),
    )
    log(f"[6/6] assembled -> {out}")
    return out


def _check_cluster(spec: StyleSpec, log) -> None:
    """Warn (don't fail) when I2V shots alternate rather than cluster."""
    from .assemble import cluster_order_ok

    movements = [s.movement_type for s in spec.shots]
    if not cluster_order_ok(movements):
        log(
            "[warn] I2V shots are not clustered in the StyleSpec order; "
            "engine-character changes may be visible at cuts."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="autohdr-v2v",
        description="Reproduce a hand-authored video style on a property's photos.",
    )
    parser.add_argument("--photos", required=True, help="folder of property photos")
    parser.add_argument("--style", required=True, help="StyleSpec JSON path")
    parser.add_argument("--out", required=True, help="output mp4 path")
    parser.add_argument("--work-dir", default=None, help="intermediate artifacts dir")
    parser.add_argument("--lut", default=None, help="optional .cube grade LUT")
    parser.add_argument(
        "--crossfade",
        type=float,
        default=0.0,
        help="transition duration in seconds (0 = hard cuts; e.g. 0.4 for "
        "motion-matched moving transitions between shots)",
    )
    parser.add_argument(
        "--no-i2v",
        action="store_true",
        help="disable image-to-video hero shots (depth-warp fallback only)",
    )
    args = parser.parse_args(argv)

    i2v_available = None
    if args.no_i2v:
        i2v_available = False

    out = run_pipeline(
        args.photos,
        args.style,
        args.out,
        work_dir=args.work_dir,
        i2v_available=i2v_available,
        lut_path=args.lut,
        crossfade_s=args.crossfade,
    )
    print(out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
