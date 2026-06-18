import logging

import pytest

from autohdr_v2v import seam


# --- pure command builders ---------------------------------------------------


def test_normalize_cmd_contains_scale_pad_fps_and_target_spec():
    cmd = seam.normalize_cmd("in.mp4", "out.mp4", 1080, 1920, 24)
    assert "ffmpeg" in cmd
    # the filtergraph carries scale, pad, fps and the target WxH + fps
    vf = cmd[cmd.index("-vf") + 1]
    assert "scale=" in vf
    assert "pad=" in vf
    assert "fps=24" in vf
    assert "1080:1920" in vf
    assert "in.mp4" in cmd and "out.mp4" in cmd


# Covers AE2: two different inputs normalized to the same WxH/fps target an identical spec.
def test_two_inputs_normalize_to_identical_spec():
    a = seam.normalize_cmd("depth_warp_clip.mp4", "a_out.mp4", 1080, 1920, 24)
    b = seam.normalize_cmd("i2v_clip.mp4", "b_out.mp4", 1080, 1920, 24)
    va = a[a.index("-vf") + 1]
    vb = b[b.index("-vf") + 1]
    # the normalization spec (filtergraph) is identical regardless of source
    assert va == vb
    assert "1080:1920" in va and "fps=24" in va


def test_lut_cmd_contains_lut3d_and_lut_path():
    cmd = seam.lut_cmd("in.mp4", "out.mp4", "grade.cube")
    vf = cmd[cmd.index("-vf") + 1]
    assert "lut3d=" in vf
    assert "grade.cube" in vf


def test_motion_blur_cmd_contains_minterpolate_and_tblend():
    cmd = seam.motion_blur_cmd("in.mp4", "out.mp4")
    vf = cmd[cmd.index("-vf") + 1]
    assert "minterpolate" in vf
    assert "tblend" in vf


# --- runner monkeypatching ---------------------------------------------------


@pytest.fixture
def recorder(monkeypatch):
    """Record every ffmpeg argv instead of invoking subprocess."""
    calls: list[list[str]] = []

    def fake_run(cmd):
        calls.append(list(cmd))

    monkeypatch.setattr(seam, "_run_ffmpeg", fake_run)
    return calls


def test_missing_lut_path_none_warns_and_does_not_raise(recorder, caplog):
    with caplog.at_level(logging.WARNING):
        out = seam.apply_lut("in.mp4", "out.mp4", None)
    assert out == "out.mp4"
    assert any("LUT" in r.message or "LUT" in r.getMessage() for r in caplog.records)
    # passthrough, not lut3d
    assert recorder and not any("-vf" in c and "lut3d=file=" in " ".join(c) for c in recorder)


def test_missing_lut_file_warns_and_passes_through(recorder, caplog, tmp_path):
    missing = str(tmp_path / "nope.cube")
    with caplog.at_level(logging.WARNING):
        seam.apply_lut("in.mp4", "out.mp4", missing)
    assert any("not found" in r.getMessage() for r in caplog.records)
    # no lut3d filter was applied
    assert not any("lut3d" in " ".join(c) for c in recorder)


def test_lut_applied_when_present(recorder, tmp_path):
    lut = tmp_path / "grade.cube"
    lut.write_text("# identity\n")
    seam.apply_lut("in.mp4", "out.mp4", str(lut))
    assert any("lut3d=file=" in " ".join(c) for c in recorder)


def test_seam_match_invokes_normalize_then_lut(recorder, tmp_path):
    lut = tmp_path / "grade.cube"
    lut.write_text("# identity\n")
    seam.seam_match(
        "clip.mp4", "out.mp4", width=1080, height=1920, fps=24, lut_path=str(lut)
    )
    # exactly two ffmpeg calls: normalize, then lut
    assert len(recorder) == 2
    normalize, lut_call = recorder
    assert any("scale=" in a for a in normalize)
    assert any("lut3d=file=" in a for a in lut_call)


def test_seam_match_with_motion_blur_runs_three_stages(recorder, tmp_path):
    lut = tmp_path / "grade.cube"
    lut.write_text("# identity\n")
    seam.seam_match(
        "clip.mp4",
        "out.mp4",
        width=1080,
        height=1920,
        fps=24,
        lut_path=str(lut),
        motion_blur=True,
    )
    assert len(recorder) == 3
    normalize, blur, lut_call = recorder
    assert any("scale=" in a for a in normalize)
    assert any("minterpolate" in a for a in blur)
    assert any("lut3d=file=" in a for a in lut_call)


def test_seam_match_lut_applied_to_every_clip(recorder, tmp_path):
    """LUT applied to each clip when present (none skipped)."""
    lut = tmp_path / "grade.cube"
    lut.write_text("# identity\n")
    for i in range(3):
        recorder.clear()
        seam.seam_match(
            f"clip{i}.mp4", f"out{i}.mp4", width=1080, height=1920, fps=24, lut_path=str(lut)
        )
        assert any("lut3d=file=" in " ".join(c) for c in recorder)


def test_seam_match_missing_lut_does_not_raise(recorder, caplog):
    with caplog.at_level(logging.WARNING):
        out = seam.seam_match("clip.mp4", "out.mp4", width=1080, height=1920, fps=24)
    assert out == "out.mp4"
    # normalize + passthrough lut stage = 2 calls, no lut3d
    assert not any("lut3d" in " ".join(c) for c in recorder)
