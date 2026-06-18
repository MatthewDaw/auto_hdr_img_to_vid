"""U12. End-to-end orchestrator tests with mocked engines.

The pipeline references stage functions at module level; we monkeypatch them so
the orchestration logic is exercised without GPU, ffmpeg, or API keys.
"""

import json
from pathlib import Path

import pytest

from autohdr_v2v import pipeline
from autohdr_v2v.classify import ClassResult
from autohdr_v2v.stylespec import Shot


def _write_style(tmp_path, shots):
    spec = {
        "name": "test-style",
        "song_path": str(tmp_path / "song.mp3"),
        "beat_cut_every_n": 2,
        "fps": 24,
        "shots": shots,
    }
    p = tmp_path / "style.json"
    p.write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "song.mp3").write_bytes(b"ID3fake")
    return p


def _photos_dir(tmp_path, n=3):
    d = tmp_path / "photos"
    d.mkdir()
    for i in range(n):
        (d / f"p{i}.jpg").write_bytes(b"\xff\xd8\xff")  # fake jpeg
    return d


class _FakeRouter:
    def __init__(self):
        self.calls = []

    def render(self, shot, start_frame_path):
        self.calls.append((shot.movement_type, start_frame_path))
        return f"clip::{shot.movement_type}"


class _FakeGrid:
    slot_durations = [2.0, 2.0]


def _patch_stages(monkeypatch, *, router, captured=None):
    captured = captured if captured is not None else {}

    def fake_classify_folder(folder, *, client=None):
        return [
            ClassResult(path=str(Path(folder) / "p0.jpg"), room_type="exterior", confidence=0.9),
            ClassResult(path=str(Path(folder) / "p1.jpg"), room_type="kitchen", confidence=0.8),
            ClassResult(path=str(Path(folder) / "p2.jpg"), room_type="living", confidence=0.7),
        ]

    def fake_grade_photo(photo_path, out_path, *, grade_prompt, grade_ref_path=None, client=None):
        return f"graded::{Path(photo_path).name}"

    def fake_seam_match(clip_path, out_path, *, width, height, fps, lut_path=None, motion_blur=False):
        captured.setdefault("seam", []).append((clip_path, width, height, fps))
        return f"seam::{clip_path}"

    def fake_compute_beat_grid(song_path, *, beat_cut_every_n, fps, offset_s=-0.040):
        return _FakeGrid()

    def fake_assemble(clip_paths, slot_durations, song_path, out_path, *, fps,
                      crossfade_s=0.0, transitions=None, work_dir=None):
        captured["assemble"] = {
            "clips": list(clip_paths),
            "durations": list(slot_durations),
            "out": out_path,
            "crossfade_s": crossfade_s,
            "transitions": transitions,
        }
        Path(out_path).write_bytes(b"MP4")
        return out_path

    monkeypatch.setattr(pipeline, "classify_folder", fake_classify_folder)
    monkeypatch.setattr(pipeline, "grade_photo", fake_grade_photo)
    monkeypatch.setattr(pipeline, "seam_match", fake_seam_match)
    monkeypatch.setattr(pipeline, "compute_beat_grid", fake_compute_beat_grid)
    monkeypatch.setattr(pipeline, "assemble", fake_assemble)
    return captured


def test_end_to_end_with_mocked_engines(tmp_path, monkeypatch):
    style = _write_style(
        tmp_path,
        [
            {"room_type": "exterior", "movement_type": "dolly_in", "duration_s": 3.0},
            {"room_type": "kitchen", "movement_type": "orbit", "duration_s": 2.5},
        ],
    )
    photos = _photos_dir(tmp_path)
    router = _FakeRouter()
    captured = _patch_stages(monkeypatch, router=router)

    out = tmp_path / "out.mp4"
    result = pipeline.run_pipeline(photos, style, out, router=router, log=lambda *a: None)

    assert result == str(out)
    assert out.read_bytes() == b"MP4"
    # one render + one assemble entry per shot
    assert len(router.calls) == 2
    assert captured["assemble"]["clips"] == ["seam::clip::dolly_in", "seam::clip::orbit"]
    assert captured["assemble"]["durations"] == [2.0, 2.0]


def test_crossfade_builds_motion_matched_transitions(tmp_path, monkeypatch):
    style = _write_style(
        tmp_path,
        [
            {"room_type": "exterior", "movement_type": "dolly_in", "duration_s": 3.0},
            {"room_type": "living", "movement_type": "truck_left", "duration_s": 3.0},
            {"room_type": "kitchen", "movement_type": "push_in", "duration_s": 3.0},
        ],
    )
    photos = _photos_dir(tmp_path)
    router = _FakeRouter()
    captured = _patch_stages(monkeypatch, router=router)

    out = tmp_path / "out.mp4"
    pipeline.run_pipeline(photos, style, out, router=router, crossfade_s=0.4,
                          log=lambda *a: None)

    a = captured["assemble"]
    assert a["crossfade_s"] == 0.4
    # one transition per cut (n-1), matched to the outgoing shot's movement
    assert a["transitions"] == ["smoothright", "slideleft"]


def test_hard_cuts_pass_no_transitions(tmp_path, monkeypatch):
    style = _write_style(
        tmp_path,
        [{"room_type": "kitchen", "movement_type": "dolly_in", "duration_s": 2.0}],
    )
    photos = _photos_dir(tmp_path)
    router = _FakeRouter()
    captured = _patch_stages(monkeypatch, router=router)
    pipeline.run_pipeline(photos, style, tmp_path / "out.mp4", router=router,
                          log=lambda *a: None)
    assert captured["assemble"]["crossfade_s"] == 0.0
    assert captured["assemble"]["transitions"] is None


def test_i2v_disabled_completes_via_depth_warp_fallback(tmp_path, monkeypatch):
    style = _write_style(
        tmp_path,
        [{"room_type": "kitchen", "movement_type": "orbit", "duration_s": 2.0}],
    )
    photos = _photos_dir(tmp_path)
    _patch_stages(monkeypatch, router=None)

    built = {}

    def fake_build_router(*, i2v_available):
        built["i2v_available"] = i2v_available

        class _R:
            def render(self, shot, frame):
                return f"clip::{shot.movement_type}"

        return _R()

    monkeypatch.setattr(pipeline, "_build_router", fake_build_router)

    out = tmp_path / "out.mp4"
    result = pipeline.run_pipeline(
        photos, style, out, i2v_available=False, log=lambda *a: None
    )
    assert result == str(out)
    assert built["i2v_available"] is False


def test_missing_style_fails_fast(tmp_path, monkeypatch):
    photos = _photos_dir(tmp_path)
    _patch_stages(monkeypatch, router=_FakeRouter())
    from autohdr_v2v.stylespec import StyleSpecError

    with pytest.raises(StyleSpecError):
        pipeline.run_pipeline(photos, tmp_path / "nope.json", tmp_path / "out.mp4",
                              router=_FakeRouter(), log=lambda *a: None)


def test_empty_photos_dir_fails_fast(tmp_path, monkeypatch):
    style = _write_style(
        tmp_path,
        [{"room_type": "kitchen", "movement_type": "dolly_in", "duration_s": 2.0}],
    )
    empty = tmp_path / "photos"
    empty.mkdir()
    captured = _patch_stages(monkeypatch, router=_FakeRouter())
    # classify returns photos from the folder name; override to empty for this test
    monkeypatch.setattr(pipeline, "classify_folder", lambda folder, *, client=None: [])

    with pytest.raises(ValueError, match="no images"):
        pipeline.run_pipeline(style.parent / "photos", style, tmp_path / "out.mp4",
                              router=_FakeRouter(), log=lambda *a: None)


def test_missing_photos_folder_fails_fast(tmp_path, monkeypatch):
    style = _write_style(
        tmp_path,
        [{"room_type": "kitchen", "movement_type": "dolly_in", "duration_s": 2.0}],
    )
    _patch_stages(monkeypatch, router=_FakeRouter())
    with pytest.raises(FileNotFoundError):
        pipeline.run_pipeline(tmp_path / "missing", style, tmp_path / "out.mp4",
                              router=_FakeRouter(), log=lambda *a: None)


def test_beat_grid_shorter_than_shots_falls_back_to_shot_durations(tmp_path, monkeypatch):
    style = _write_style(
        tmp_path,
        [
            {"room_type": "exterior", "movement_type": "dolly_in", "duration_s": 3.0},
            {"room_type": "kitchen", "movement_type": "truck_left", "duration_s": 2.0},
            {"room_type": "living", "movement_type": "push_in", "duration_s": 1.5},
        ],
    )
    photos = _photos_dir(tmp_path)
    captured = _patch_stages(monkeypatch, router=_FakeRouter())

    # grid with a single slot must be reconciled across 3 shots without error
    class _OneSlot:
        slot_durations = [2.0]

    monkeypatch.setattr(
        pipeline, "compute_beat_grid",
        lambda song_path, *, beat_cut_every_n, fps, offset_s=-0.040: _OneSlot(),
    )

    out = tmp_path / "out.mp4"
    pipeline.run_pipeline(photos, style, out, router=_FakeRouter(), log=lambda *a: None)
    # one duration per shot regardless of grid length
    assert len(captured["assemble"]["durations"]) == 3
