"""U10. Beat grid.

Compute a song's cut grid from its beats. The grid is the temporal spine the
assembly stage (U11) trims clips to: cut times land every ``beat_cut_every_n``
beats and per-slot durations are snapped to frame boundaries so cuts fall on
exact video frames.

librosa is imported lazily inside :func:`compute_beat_grid` so this module
imports (and its pure helpers can be tested) without librosa installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# The -40ms offset is a documented starting heuristic, not a constant: it nudges
# cuts slightly ahead of the detected beat so they read as on-beat to a viewer.
# U0 confirms it on the actual song; expose it as a parameter so it can be tuned.
DEFAULT_OFFSET_S: float = -0.040


@dataclass(frozen=True)
class BeatGrid:
    """The computed cut grid for a song.

    beat_times: every detected beat, in seconds (monotonic increasing).
    cut_times: the times cuts land, in seconds — every Nth beat with the offset
        applied (also monotonic increasing).
    slot_durations: per-slot on-screen durations between consecutive cut times,
        each snapped to a whole number of frames at ``fps``.
    fps: frames per second the durations are snapped to.
    """

    beat_times: list[float]
    cut_times: list[float]
    slot_durations: list[float]
    fps: int


def snap_to_frame(duration_s: float, fps: int) -> float:
    """Snap a duration (seconds) to the nearest whole frame at ``fps``."""
    return round(duration_s * fps) / fps


def cut_times_from_beats(
    beat_times: list[float], every_n: int, offset_s: float = DEFAULT_OFFSET_S
) -> list[float]:
    """Derive cut times from beat times.

    A cut lands on every ``every_n``-th beat (starting at the first beat), with
    ``offset_s`` added to every cut time so the offset shifts the whole grid
    consistently. Pure: takes beat times directly, no librosa.
    """
    if every_n < 1:
        raise ValueError(f"every_n must be >= 1, got {every_n}")
    selected = beat_times[::every_n]
    return [t + offset_s for t in selected]


def slot_durations(cut_times: list[float], fps: int) -> list[float]:
    """Per-slot durations between consecutive cut times, frame-snapped.

    Returns one duration per gap between consecutive cut times; an empty list
    when there are fewer than two cut times. Pure: no librosa.
    """
    if fps < 1:
        raise ValueError(f"fps must be >= 1, got {fps}")
    return [
        snap_to_frame(cut_times[i + 1] - cut_times[i], fps)
        for i in range(len(cut_times) - 1)
    ]


def compute_beat_grid(
    song_path: str,
    *,
    beat_cut_every_n: int,
    fps: int,
    offset_s: float = DEFAULT_OFFSET_S,
) -> BeatGrid:
    """Detect beats in ``song_path`` and compute its cut grid.

    Uses ``librosa.beat.beat_track(y, sr, units='time')`` for beat detection.
    librosa is imported lazily so this module is importable without it.

    Raises FileNotFoundError if ``song_path`` does not exist.
    """
    if not os.path.isfile(song_path):
        raise FileNotFoundError(f"song not found: {song_path}")

    import librosa  # lazy: keeps the module importable without librosa

    y, sr = librosa.load(song_path)
    _tempo, beat_times = librosa.beat.beat_track(y=y, sr=sr, units="time")
    beat_times = [float(t) for t in beat_times]

    cut_times = cut_times_from_beats(beat_times, beat_cut_every_n, offset_s)
    durations = slot_durations(cut_times, fps)
    return BeatGrid(
        beat_times=beat_times,
        cut_times=cut_times,
        slot_durations=durations,
        fps=fps,
    )
