"""U7 tests — pure depth-warp logic only.

torch / transformers / cv2 are NOT installed; the module imports them lazily
inside methods, so this file imports cleanly. The optional render test injects
fake ``cv2`` / depth-model modules so we can assert frame-writing behaviour
without the real heavy libraries.
"""

from __future__ import annotations

import sys
import types

import pytest

from autohdr_v2v.render.depth_warp import (
    DEFAULT_PARALLAX_CAP,
    DepthWarpError,
    DepthWarpRenderer,
    camera_path,
    clamp_translation,
)
from autohdr_v2v.stylespec import Shot

DEPTH_WARP_MOVEMENTS = [
    "dolly_in",
    "dolly_out",
    "truck_left",
    "truck_right",
    "crane_up",
    "crane_down",
    "push_in",
    "slow_pan",
]


# --------------------------------------------------------------------------- #
# camera_path
# --------------------------------------------------------------------------- #
def test_camera_path_dolly_in_count_and_monotonic_scale():
    n = 48
    path = camera_path("dolly_in", n)
    assert len(path) == n

    scales = [s for _, s in path]
    # dolly_in zooms IN -> scale strictly grows (after the eased start).
    assert scales[0] == pytest.approx(1.0)
    assert scales[-1] > scales[0]
    for a, b in zip(scales, scales[1:]):
        assert b >= a - 1e-9  # monotonically non-decreasing


def test_camera_path_within_cap():
    cap = 0.04
    for mv in DEPTH_WARP_MOVEMENTS:
        for tx, _ in camera_path(mv, 30, cap=cap):
            assert abs(tx) <= cap + 1e-9


def test_camera_path_all_known_movements_return_n_frames():
    for mv in DEPTH_WARP_MOVEMENTS:
        assert len(camera_path(mv, 12)) == 12


def test_camera_path_single_frame():
    path = camera_path("dolly_in", 1)
    assert len(path) == 1
    tx, scale = path[0]
    assert tx == pytest.approx(0.0)
    assert scale == pytest.approx(1.0)


def test_camera_path_unknown_movement_raises_clear_error():
    with pytest.raises(DepthWarpError) as exc:
        camera_path("orbit", 24)
    msg = str(exc.value)
    assert "orbit" in msg
    assert "dolly_in" in msg  # lists the known vocabulary


def test_camera_path_bad_n_frames_raises():
    with pytest.raises(DepthWarpError):
        camera_path("dolly_in", 0)


def test_truck_left_translates_negative_and_truck_right_positive():
    left = camera_path("truck_left", 20)
    right = camera_path("truck_right", 20)
    assert left[-1][0] < 0
    assert right[-1][0] > 0


# --------------------------------------------------------------------------- #
# clamp_translation
# --------------------------------------------------------------------------- #
def test_clamp_translation_never_exceeds_cap():
    cap = DEFAULT_PARALLAX_CAP
    assert clamp_translation(1.0, cap) == pytest.approx(cap)
    assert clamp_translation(-1.0, cap) == pytest.approx(-cap)
    assert clamp_translation(0.0, cap) == pytest.approx(0.0)
    assert clamp_translation(cap / 2, cap) == pytest.approx(cap / 2)


def test_clamp_translation_handles_negative_cap():
    # A negative cap is treated by magnitude.
    assert abs(clamp_translation(10.0, -0.03)) == pytest.approx(0.03)


# --------------------------------------------------------------------------- #
# protocol conformance
# --------------------------------------------------------------------------- #
def test_renderer_satisfies_protocol():
    from autohdr_v2v.render.base import Renderer

    assert isinstance(DepthWarpRenderer(), Renderer)


# --------------------------------------------------------------------------- #
# Optional: render_shot with fake cv2 / depth model (no real heavy libs).
# --------------------------------------------------------------------------- #
class _FakeNdarrayWriter:
    """Records how many frames render_shot writes."""

    def __init__(self):
        self.count = 0
        self.released = False

    def isOpened(self):
        return True

    def write(self, frame):
        self.count += 1

    def release(self):
        self.released = True


def _install_fake_cv2(monkeypatch, writer):
    import numpy as np

    cv2 = types.ModuleType("cv2")
    cv2.IMREAD_COLOR = 1
    cv2.INTER_LINEAR = 1
    cv2.COLOR_BGR2HSV = 40
    cv2.BORDER_CONSTANT = 0
    cv2.INPAINT_TELEA = 1

    cv2.imread = lambda path, flag=1: np.zeros((16, 24, 3), dtype=np.uint8)
    cv2.resize = lambda img, size, interpolation=1: np.zeros(
        (size[1], size[0]), dtype=np.float32
    )
    cv2.cvtColor = lambda img, code: np.zeros((16, 24, 3), dtype=np.uint8)
    cv2.remap = lambda img, mx, my, interpolation=1, borderMode=0, borderValue=0: (
        np.zeros((16, 24, 3), dtype=np.uint8)
    )
    cv2.dilate = lambda src, kernel, iterations=1: src
    cv2.inpaint = lambda img, mask, r, flag: img
    cv2.GaussianBlur = lambda src, ksize, sigma: src
    cv2.VideoWriter_fourcc = lambda *a: 0
    cv2.VideoWriter = lambda *a, **k: writer

    monkeypatch.setitem(sys.modules, "cv2", cv2)


def test_render_shot_writes_n_frames_with_fakes(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")

    writer = _FakeNdarrayWriter()
    _install_fake_cv2(monkeypatch, writer)

    renderer = DepthWarpRenderer(
        out_dir=str(tmp_path / "out"),
        cache_dir=str(tmp_path / "cache"),
        fps=24,
    )
    # Bypass the real depth model entirely.
    monkeypatch.setattr(
        renderer, "_estimate_depth", lambda p: np.full((16, 24), 0.5, dtype=np.float32)
    )

    # render_shot checks the file exists before reading it.
    frame_path = tmp_path / "frame.png"
    frame_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    shot = Shot(room_type="kitchen", movement_type="dolly_in", duration_s=2.0)
    clip = renderer.render_shot(shot, str(frame_path))

    assert writer.count == 48  # 2.0s * 24fps
    assert writer.released
    assert clip.endswith(".mp4")


def test_render_shot_missing_file_raises():
    renderer = DepthWarpRenderer()
    with pytest.raises(DepthWarpError):
        renderer.render_shot(
            Shot(room_type="x", movement_type="dolly_in", duration_s=1.0),
            "definitely_does_not_exist_12345.png",
        )
