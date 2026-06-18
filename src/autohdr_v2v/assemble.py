"""U11. Assembly and audio mux.

Trim normalized clips to their beat-grid slot durations, concatenate them in
shot order, and mux the song into a single mp4. Defaults to *hard cuts* via the
ffmpeg concat demuxer so cut boundaries land exactly on the beat grid; crossfades
(`xfade`) are used only when ``crossfade_s > 0``.

Everything that decides *what* ffmpeg should do is a pure, testable helper. The
actual subprocess invocation is funnelled through a single guarded runner so
tests can monkeypatch it and ffmpeg is never required to run the suite.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .movements import Engine, engine_for

# Precision used when accumulating xfade offsets so they never drift.
_OFFSET_NDIGITS = 4


# --------------------------------------------------------------------------- #
# Guarded subprocess runner (the only place that touches ffmpeg).
# --------------------------------------------------------------------------- #
def run_ffmpeg(cmd: list[str]) -> None:
    """Run one ffmpeg command. Monkeypatch this in tests.

    Raises RuntimeError on a non-zero exit so a failed encode never produces a
    silently-truncated video.
    """
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}"
        )


# --------------------------------------------------------------------------- #
# Pure helpers.
# --------------------------------------------------------------------------- #
def frame_round(duration_s: float, fps: int) -> float:
    """Snap a duration to the nearest whole frame: round(d*fps)/fps."""
    return round(duration_s * fps) / fps


def trim_cmd(in_path: str, out_path: str, duration_s: float, fps: int) -> list[str]:
    """ffmpeg command to trim ``in_path`` to ``duration_s`` (frame-snapped).

    Policy for a clip *shorter* than its slot: ``tpad=stop_mode=clone`` holds the
    last frame to fill the slot, so a short clip never leaves a black gap. The
    ``-t`` cap then bounds the output to exactly the slot length. Clips longer
    than the slot are simply cut at ``-t``.
    """
    dur = frame_round(duration_s, fps)
    return [
        "ffmpeg",
        "-y",
        "-i",
        in_path,
        # Hold the last frame for short clips (no black gap), then cap length.
        "-vf",
        "tpad=stop_mode=clone:stop_duration=3600",
        "-t",
        f"{dur:.4f}",
        "-r",
        str(fps),
        "-an",
        out_path,
    ]


def concat_file_contents(clip_paths: list[str]) -> str:
    """Body of an ffmpeg concat-demuxer list file.

    Each clip becomes a ``file '<path>'`` line in shot order. Paths are written
    with forward slashes and single quotes escaped, as the demuxer expects.
    """
    lines = []
    for p in clip_paths:
        safe = str(p).replace("\\", "/").replace("'", r"'\''")
        lines.append(f"file '{safe}'")
    return "\n".join(lines) + "\n"


def xfade_offsets(durations: list[float], crossfade_s: float) -> list[float]:
    """Cumulative ``xfade`` offsets for an N-clip crossfade chain.

    For a chain of N clips each transition starts ``crossfade_s`` before the end
    of the running composite, so offsets accumulate as
    ``sum(prev durations) - i*crossfade_s``. Offsets are accumulated as integer
    ten-thousandths to guarantee no floating-point drift, then rendered back to
    floats at 4-decimal precision.

    Returns N-1 offsets (one per transition); empty for <2 clips.
    """
    if len(durations) < 2:
        return []
    scale = 10 ** _OFFSET_NDIGITS
    cf = round(crossfade_s * scale)
    offsets: list[float] = []
    cum = 0  # cumulative duration in ten-thousandths
    for i in range(len(durations) - 1):
        cum += round(durations[i] * scale)
        # i transitions already removed cf each from the timeline.
        off = cum - (i + 1) * cf
        offsets.append(off / scale)
    return offsets


def total_xfade_duration(durations: list[float], crossfade_s: float) -> float:
    """Total composite duration of an xfade chain (sum - (N-1)*crossfade)."""
    scale = 10 ** _OFFSET_NDIGITS
    total = sum(round(d * scale) for d in durations)
    total -= max(0, len(durations) - 1) * round(crossfade_s * scale)
    return total / scale


def mux_cmd(video_path: str, song_path: str, out_path: str) -> list[str]:
    """ffmpeg command to mux a song onto a finished video track.

    Video is stream-copied; audio is encoded to AAC; ``-shortest`` clamps the
    result to the video length so a long song does not pad the tail.
    """
    return [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-i",
        song_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        out_path,
    ]


def reconcile_shot_count(shot_count: int, n_slots: int) -> list[int]:
    """Reconcile a StyleSpec shot count against the beat-grid slot count.

    Returns the slot-index plan: a list of length ``shot_count`` where entry
    ``i`` is the beat-grid slot index supplying shot ``i``'s duration.

    - More slots than shots: clamp to ``shot_count`` (extra trailing slots are
      dropped) -> ``[0, 1, ..., shot_count-1]``.
    - Fewer slots than shots: the final slot is reused (extended) to cover the
      remaining shots -> ``[0, 1, ..., n_slots-1, n_slots-1, ...]``.
    """
    if shot_count < 1:
        raise ValueError("shot_count must be >= 1")
    if n_slots < 1:
        raise ValueError("n_slots must be >= 1")
    plan: list[int] = []
    last = n_slots - 1
    for i in range(shot_count):
        plan.append(i if i < n_slots else last)
    return plan


def i2v_runs(movements: list[str]) -> list[tuple[int, int]]:
    """Report contiguous runs of I2V shots as ``(start, length)`` pairs.

    Used to verify that I2V clips *cluster* (one long run) rather than alternate
    with depth-warp clips (many length-1 runs). U12 supplies the final shot
    order; this helper only reports adjacency so sequencing can be checked.
    """
    runs: list[tuple[int, int]] = []
    start = None
    for i, m in enumerate(movements):
        if engine_for(m) is Engine.I2V:
            if start is None:
                start = i
        else:
            if start is not None:
                runs.append((start, i - start))
                start = None
    if start is not None:
        runs.append((start, len(movements) - start))
    return runs


def cluster_order_ok(movements: list[str]) -> bool:
    """True when I2V shots form at most one contiguous run (clustered).

    Alternating engines produce multiple I2V runs; a clustered order produces
    zero or one. U12 is responsible for producing a clustered order; this is the
    verification predicate.
    """
    return len(i2v_runs(movements)) <= 1


# --------------------------------------------------------------------------- #
# Orchestration.
# --------------------------------------------------------------------------- #
def assemble(
    clip_paths: list[str],
    slot_durations: list[float],
    song_path: str,
    out_path: str,
    *,
    fps: int,
    crossfade_s: float = 0.0,
    transitions: list[str] | None = None,
    work_dir: str | Path | None = None,
) -> str:
    """Trim, concatenate, and mux clips into a final mp4 at ``out_path``.

    ``clip_paths`` and ``slot_durations`` are parallel lists in shot order.
    Defaults to hard cuts (concat demuxer); a positive ``crossfade_s`` switches
    to an ``xfade`` chain with the crossfade subtracted from adjoining slots.
    ``transitions`` (length len(clips)-1) sets the xfade transition per cut;
    when None, every cut uses a plain dissolve.

    Raises FileNotFoundError if any listed clip is missing (so a dropped clip
    fails loudly rather than yielding a truncated video).
    """
    if len(clip_paths) != len(slot_durations):
        raise ValueError("clip_paths and slot_durations must be the same length.")
    if not clip_paths:
        raise ValueError("No clips to assemble.")
    for p in clip_paths:
        if not Path(p).exists():
            raise FileNotFoundError(f"Clip missing from sequence: {p}")

    out_path = str(out_path)
    work = Path(work_dir) if work_dir is not None else Path(out_path).resolve().parent
    work.mkdir(parents=True, exist_ok=True)

    # 1) Trim each clip to its (frame-snapped) slot duration.
    trimmed: list[str] = []
    for i, (clip, dur) in enumerate(zip(clip_paths, slot_durations)):
        t_out = str(work / f"_trim_{i:04d}.mp4")
        run_ffmpeg(trim_cmd(clip, t_out, dur, fps))
        trimmed.append(t_out)

    silent_video = str(work / "_assembled.mp4")

    if crossfade_s > 0 and len(trimmed) >= 2:
        run_ffmpeg(
            _xfade_cmd(
                trimmed, slot_durations, crossfade_s, fps, silent_video, transitions
            )
        )
    else:
        list_path = work / "_concat.txt"
        # Absolute paths: the concat demuxer resolves relative entries against
        # the list file's own directory, not the cwd.
        abs_trimmed = [str(Path(t).resolve()) for t in trimmed]
        list_path.write_text(concat_file_contents(abs_trimmed), encoding="utf-8")
        run_ffmpeg(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_path),
                "-c",
                "copy",
                silent_video,
            ]
        )

    # 3) Mux the song.
    run_ffmpeg(mux_cmd(silent_video, song_path, out_path))
    return out_path


# Map each movement to an xfade transition that continues its motion through
# the cut, so the camera appears to carry into the next room rather than jump.
MOVEMENT_TRANSITIONS: dict[str, str] = {
    "dolly_in": "smoothright",
    "push_in": "smoothright",
    "dolly_out": "smoothleft",
    "truck_left": "slideleft",
    "truck_right": "slideright",
    "slow_pan": "smoothleft",
    "crane_up": "slideup",
    "crane_down": "slidedown",
    "orbit": "fadeblack",
    "reveal": "fade",
    "fire_water": "fade",
    "sky_hyperlapse": "fade",
}
DEFAULT_TRANSITION = "fade"


def transition_for(movement_type: str) -> str:
    """Pick the transition that visually continues a movement through the cut."""
    return MOVEMENT_TRANSITIONS.get(movement_type, DEFAULT_TRANSITION)


def _xfade_cmd(
    clips: list[str],
    durations: list[float],
    crossfade_s: float,
    fps: int,
    out_path: str,
    transitions: list[str] | None = None,
) -> list[str]:
    """Build a chained ``xfade`` ffmpeg command with per-boundary transitions.

    `transitions[i]` is the transition applied at the cut between clip i and
    i+1 (length == len(clips) - 1). Defaults to a plain dissolve everywhere.
    Inputs are pre-normalized (fps/timebase/SAR/pixfmt) so xfade chains cleanly.
    """
    offsets = xfade_offsets(durations, crossfade_s)
    n_boundaries = len(offsets)
    if transitions is None:
        transitions = [DEFAULT_TRANSITION] * n_boundaries
    if len(transitions) != n_boundaries:
        raise ValueError(
            f"expected {n_boundaries} transitions, got {len(transitions)}"
        )

    cmd: list[str] = ["ffmpeg", "-y"]
    for c in clips:
        cmd += ["-i", c]

    filters: list[str] = []
    # Normalize every input so xfade's inputs agree on fps/timebase/SAR/pixfmt.
    for i in range(len(clips)):
        filters.append(
            f"[{i}:v]fps={fps},settb=AVTB,setsar=1,format=yuv420p[p{i}]"
        )

    prev = "p0"
    for i, off in enumerate(offsets):
        out_label = "vout" if i == n_boundaries - 1 else f"v{i}"
        filters.append(
            f"[{prev}][p{i + 1}]"
            f"xfade=transition={transitions[i]}:duration={crossfade_s:.4f}:offset={off:.4f}"
            f"[{out_label}]"
        )
        prev = out_label

    cmd += [
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[vout]",
        "-r",
        str(fps),
        # Force 4:2:0 chroma; xfade can emit yuv444p, which many players
        # (e.g. Windows' built-in) refuse to decode.
        "-pix_fmt",
        "yuv420p",
        "-an",
        out_path,
    ]
    return cmd
