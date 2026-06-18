"""Tests for U11 assembly and audio mux.

ffmpeg is never invoked: the guarded runner is monkeypatched to record commands.
"""

from __future__ import annotations

import pytest

from autohdr_v2v import assemble as A


# --------------------------------------------------------------------------- #
# Transitions.
# --------------------------------------------------------------------------- #
def test_transition_for_matches_movement_direction():
    assert A.transition_for("truck_left") == "slideleft"
    assert A.transition_for("truck_right") == "slideright"
    assert A.transition_for("crane_up") == "slideup"
    assert A.transition_for("dolly_in") == "smoothright"
    # unknown movement falls back to a plain dissolve
    assert A.transition_for("nonsense") == A.DEFAULT_TRANSITION


def test_xfade_cmd_uses_per_boundary_transitions():
    cmd = A._xfade_cmd(
        ["a.mp4", "b.mp4", "c.mp4"],
        [2.0, 2.0, 2.0],
        0.4,
        24,
        "out.mp4",
        transitions=["slideleft", "smoothright"],
    )
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "xfade=transition=slideleft" in fc
    assert "xfade=transition=smoothright" in fc
    # inputs are pre-normalized so xfade chains cleanly
    assert "setsar=1" in fc and "settb=AVTB" in fc


def test_xfade_cmd_rejects_wrong_transition_count():
    with pytest.raises(ValueError, match="transitions"):
        A._xfade_cmd(["a.mp4", "b.mp4", "c.mp4"], [2.0, 2.0, 2.0], 0.4, 24,
                     "out.mp4", transitions=["slideleft"])


# --------------------------------------------------------------------------- #
# Pure helpers.
# --------------------------------------------------------------------------- #
def test_covers_AE3_hard_cut_boundaries_equal_cumulative_slot_sums():
    # Covers AE3: with hard cuts, each cut boundary equals the cumulative sum of
    # the preceding slot durations (frame-snapped). Asserted via the trim plan.
    fps = 24
    slots = [1.0, 0.5, 2.0, 0.75]
    # Each trimmed clip is exactly its frame-snapped slot length.
    trimmed = [A.frame_round(d, fps) for d in slots]
    boundaries = []
    acc = 0.0
    for d in trimmed:
        acc += d
        boundaries.append(round(acc, 6))
    expected = [1.0, 1.5, 3.5, 4.25]
    assert boundaries == expected
    # And the trim command bakes in the same per-slot duration.
    cmd = A.trim_cmd("in.mp4", "out.mp4", 0.5, fps)
    assert "-t" in cmd
    assert cmd[cmd.index("-t") + 1] == "0.5000"


def test_xfade_offsets_no_drift_over_many_clips():
    fps = 24
    n = 200
    durs = [1.0 / 3] * n  # repeating decimal stresses float accumulation
    cf = 0.1
    offsets = A.xfade_offsets(durs, cf)
    assert len(offsets) == n - 1
    # Offsets strictly increasing; final offset matches the closed form exactly.
    assert offsets == sorted(offsets)
    scale = 10_000
    expected_last = (sum(round(d * scale) for d in durs[:-1]) - (n - 1) * round(cf * scale)) / scale
    assert offsets[-1] == pytest.approx(expected_last, abs=1e-9)
    # Total duration is frame-representable and matches closed form (no drift).
    total = A.total_xfade_duration(durs, cf)
    expected_total = (sum(round(d * scale) for d in durs) - (n - 1) * round(cf * scale)) / scale
    assert total == pytest.approx(expected_total, abs=1e-9)


def test_xfade_offsets_short_chains():
    assert A.xfade_offsets([], 0.1) == []
    assert A.xfade_offsets([1.0], 0.1) == []
    assert A.xfade_offsets([1.0, 1.0], 0.2) == [0.8]


def test_concat_file_contents_shot_order_and_escaping():
    body = A.concat_file_contents(["a/one.mp4", "b\\two.mp4"])
    lines = body.strip().splitlines()
    assert lines == ["file 'a/one.mp4'", "file 'b/two.mp4'"]
    assert body.endswith("\n")


def test_mux_cmd_uses_aac_and_shortest():
    cmd = A.mux_cmd("v.mp4", "song.mp3", "out.mp4")
    assert "aac" in cmd
    assert "-shortest" in cmd
    assert "copy" in cmd  # video stream-copied


# --------------------------------------------------------------------------- #
# reconcile_shot_count.
# --------------------------------------------------------------------------- #
def test_reconcile_more_slots_than_shots_clamps():
    plan = A.reconcile_shot_count(shot_count=3, n_slots=5)
    assert plan == [0, 1, 2]  # extra slots dropped


def test_reconcile_fewer_slots_than_shots_extends_final():
    plan = A.reconcile_shot_count(shot_count=5, n_slots=3)
    assert plan == [0, 1, 2, 2, 2]  # final slot reused/extended


def test_reconcile_equal():
    assert A.reconcile_shot_count(4, 4) == [0, 1, 2, 3]


def test_reconcile_rejects_nonpositive():
    with pytest.raises(ValueError):
        A.reconcile_shot_count(0, 3)
    with pytest.raises(ValueError):
        A.reconcile_shot_count(3, 0)


# --------------------------------------------------------------------------- #
# i2v clustering.
# --------------------------------------------------------------------------- #
def test_i2v_runs_and_cluster_order():
    # alternating: many single-element I2V runs -> not ok.
    alt = ["dolly_in", "orbit", "dolly_in", "orbit"]
    assert A.i2v_runs(alt) == [(1, 1), (3, 1)]
    assert A.cluster_order_ok(alt) is False
    # clustered: one contiguous I2V run -> ok.
    clustered = ["dolly_in", "dolly_out", "orbit", "reveal"]
    assert A.i2v_runs(clustered) == [(2, 2)]
    assert A.cluster_order_ok(clustered) is True
    # no I2V at all -> ok.
    assert A.cluster_order_ok(["dolly_in", "push_in"]) is True


# --------------------------------------------------------------------------- #
# Orchestration (monkeypatched runner).
# --------------------------------------------------------------------------- #
def _make_clips(tmp_path, n):
    paths = []
    for i in range(n):
        p = tmp_path / f"clip{i}.mp4"
        p.write_bytes(b"\x00")
        paths.append(str(p))
    return paths


def test_assemble_hard_cut_command_sequence(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(A, "run_ffmpeg", lambda cmd: calls.append(cmd))
    song = tmp_path / "song.mp3"
    song.write_bytes(b"\x00")
    clips = _make_clips(tmp_path, 3)
    out = str(tmp_path / "final.mp4")

    result = A.assemble(clips, [1.0, 1.0, 1.0], str(song), out, fps=24)
    assert result == out

    # 3 trims + 1 concat + 1 mux.
    assert len(calls) == 5
    assert all(c[:2] == ["ffmpeg", "-y"] for c in calls)
    assert all("-t" in c for c in calls[:3])  # trims
    assert "concat" in calls[3]  # hard-cut concat demuxer
    assert "aac" in calls[4] and "-shortest" in calls[4]  # mux last


def test_assemble_xfade_path_used_when_crossfade_positive(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(A, "run_ffmpeg", lambda cmd: calls.append(cmd))
    song = tmp_path / "song.mp3"
    song.write_bytes(b"\x00")
    clips = _make_clips(tmp_path, 2)
    out = str(tmp_path / "final.mp4")

    A.assemble(clips, [2.0, 2.0], str(song), out, fps=24, crossfade_s=0.5)
    # 2 trims + 1 xfade + 1 mux.
    assert len(calls) == 4
    xfade = calls[2]
    assert "-filter_complex" in xfade
    fc = xfade[xfade.index("-filter_complex") + 1]
    assert "xfade" in fc and "offset=1.5000" in fc  # 2.0 - 1*0.5
    assert "concat" not in fc


def test_assemble_short_clip_holds_last_frame_no_black_gap(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(A, "run_ffmpeg", lambda cmd: calls.append(cmd))
    song = tmp_path / "song.mp3"
    song.write_bytes(b"\x00")
    clips = _make_clips(tmp_path, 1)
    out = str(tmp_path / "final.mp4")

    A.assemble(clips, [3.0], str(song), out, fps=24)
    trim = calls[0]
    vf = trim[trim.index("-vf") + 1]
    # Policy: clone (hold) the last frame to fill the slot, not pad black.
    assert "tpad" in vf and "stop_mode=clone" in vf


def test_assemble_missing_clip_raises_no_truncated_video(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(A, "run_ffmpeg", lambda cmd: calls.append(cmd))
    song = tmp_path / "song.mp3"
    song.write_bytes(b"\x00")
    clips = _make_clips(tmp_path, 2)
    clips.append(str(tmp_path / "does_not_exist.mp4"))
    out = str(tmp_path / "final.mp4")

    with pytest.raises(FileNotFoundError):
        A.assemble(clips, [1.0, 1.0, 1.0], str(song), out, fps=24)
    assert calls == []  # failed before any ffmpeg work


def test_assemble_length_mismatch_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "run_ffmpeg", lambda cmd: None)
    song = tmp_path / "song.mp3"
    song.write_bytes(b"\x00")
    clips = _make_clips(tmp_path, 2)
    with pytest.raises(ValueError):
        A.assemble(clips, [1.0], str(song), str(tmp_path / "o.mp4"), fps=24)


def test_run_ffmpeg_raises_on_nonzero(monkeypatch):
    class P:
        returncode = 1
        stderr = "boom"

    monkeypatch.setattr(A.subprocess, "run", lambda *a, **k: P())
    with pytest.raises(RuntimeError):
        A.run_ffmpeg(["ffmpeg", "-version"])
