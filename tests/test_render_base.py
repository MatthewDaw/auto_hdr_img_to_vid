from autohdr_v2v.render.base import MovementRouter, Renderer
from autohdr_v2v.stylespec import Shot


class _StubRenderer:
    def __init__(self, label):
        self.label = label
        self.calls = []

    def render_shot(self, shot: Shot, start_frame_path: str) -> str:
        self.calls.append((shot, start_frame_path))
        return f"{self.label}:{shot.movement_type}.mp4"


def _shot(movement):
    return Shot(room_type="kitchen", movement_type=movement, duration_s=2.0)


def test_stub_satisfies_renderer_protocol():
    assert isinstance(_StubRenderer("x"), Renderer)


def test_depth_move_routes_to_depth_warp():
    dw, i2v = _StubRenderer("dw"), _StubRenderer("i2v")
    router = MovementRouter(dw, i2v)
    assert router.render(_shot("dolly_in"), "frame.png") == "dw:dolly_in.mp4"
    assert dw.calls and not i2v.calls


def test_i2v_move_routes_to_i2v_when_available():
    dw, i2v = _StubRenderer("dw"), _StubRenderer("i2v")
    router = MovementRouter(dw, i2v)
    assert router.render(_shot("orbit"), "frame.png") == "i2v:orbit.mp4"
    assert i2v.calls and not dw.calls


def test_i2v_move_falls_back_to_depth_warp_when_unavailable():
    dw, i2v = _StubRenderer("dw"), _StubRenderer("i2v")
    router = MovementRouter(dw, i2v, i2v_available=False)
    assert router.render(_shot("orbit"), "frame.png") == "dw:orbit.mp4"
    assert dw.calls and not i2v.calls


def test_i2v_move_falls_back_when_no_i2v_renderer_supplied():
    dw = _StubRenderer("dw")
    router = MovementRouter(dw, None)
    assert router.render(_shot("reveal"), "frame.png") == "dw:reveal.mp4"


def test_router_passes_graded_start_frame_through():
    dw = _StubRenderer("dw")
    router = MovementRouter(dw, None)
    router.render(_shot("push_in"), "graded/frame_07.png")
    _, start = dw.calls[0]
    assert start == "graded/frame_07.png"
