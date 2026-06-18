"""Tests for U10 beat grid.

The pure helpers (cut_times_from_beats, slot_durations) are tested directly with
synthetic beat lists. compute_beat_grid is tested with librosa stubbed in via
sys.modules so the suite never requires librosa installed.
"""

from __future__ import annotations

import sys
import types

import pytest

from autohdr_v2v.beatgrid import (
    DEFAULT_OFFSET_S,
    BeatGrid,
    compute_beat_grid,
    cut_times_from_beats,
    slot_durations,
)

FPS = 24
# Synthetic monotonic beats: 120 BPM => 0.5s spacing, 16 beats.
BEATS = [round(i * 0.5, 6) for i in range(16)]


def test_happy_path_cut_grid_every_n_and_monotonic():
    cuts = cut_times_from_beats(BEATS, every_n=4, offset_s=0.0)
    # Every 4th beat: indices 0,4,8,12 -> 0.0, 2.0, 4.0, 6.0.
    assert cuts == [0.0, 2.0, 4.0, 6.0]
    assert all(cuts[i] < cuts[i + 1] for i in range(len(cuts) - 1))


def test_slot_durations_frame_aligned():
    # Non-frame-aligned gaps should be snapped to multiples of 1/fps.
    cuts = [0.0, 0.5, 1.13, 2.0]
    durs = slot_durations(cuts, FPS)
    tol = 1e-9
    for d in durs:
        frames = d * FPS
        assert abs(frames - round(frames)) < tol, f"{d} not frame-aligned at {FPS}fps"


def test_offset_shifts_all_cuts_consistently():
    base = cut_times_from_beats(BEATS, every_n=4, offset_s=0.0)
    shifted = cut_times_from_beats(BEATS, every_n=4, offset_s=DEFAULT_OFFSET_S)
    assert len(base) == len(shifted)
    for b, s in zip(base, shifted):
        assert s == pytest.approx(b + DEFAULT_OFFSET_S)


def test_offset_preserves_slot_durations():
    # A constant offset cancels out in consecutive differences.
    no_offset = slot_durations(cut_times_from_beats(BEATS, 4, 0.0), FPS)
    offset = slot_durations(cut_times_from_beats(BEATS, 4, DEFAULT_OFFSET_S), FPS)
    assert no_offset == pytest.approx(offset)


def test_every_n_must_be_positive():
    with pytest.raises(ValueError):
        cut_times_from_beats(BEATS, every_n=0, offset_s=0.0)


def test_missing_audio_path_raises_clearly():
    with pytest.raises(FileNotFoundError, match="song not found"):
        compute_beat_grid("does/not/exist.wav", beat_cut_every_n=4, fps=FPS)


def _install_fake_librosa(beats):
    """Install a stub librosa module returning ``beats`` from beat_track."""
    fake = types.ModuleType("librosa")
    fake_beat = types.ModuleType("librosa.beat")

    def load(path):  # noqa: ARG001
        return ([0.0], 22050)

    def beat_track(*, y, sr, units):  # noqa: ARG001
        assert units == "time"
        return (120.0, list(beats))

    fake.load = load
    fake.beat = fake_beat
    fake_beat.beat_track = beat_track
    sys.modules["librosa"] = fake
    sys.modules["librosa.beat"] = fake_beat


def test_compute_beat_grid_with_stubbed_librosa(tmp_path, monkeypatch):
    song = tmp_path / "song.wav"
    song.write_bytes(b"fake audio")
    _install_fake_librosa(BEATS)
    monkeypatch.delitem(sys.modules, "librosa", raising=False)
    _install_fake_librosa(BEATS)

    grid = compute_beat_grid(str(song), beat_cut_every_n=4, fps=FPS, offset_s=0.0)

    assert isinstance(grid, BeatGrid)
    assert grid.beat_times == BEATS
    assert grid.cut_times == [0.0, 2.0, 4.0, 6.0]
    assert grid.fps == FPS
    assert len(grid.slot_durations) == len(grid.cut_times) - 1
    for d in grid.slot_durations:
        frames = d * FPS
        assert abs(frames - round(frames)) < 1e-9

    sys.modules.pop("librosa", None)
    sys.modules.pop("librosa.beat", None)
