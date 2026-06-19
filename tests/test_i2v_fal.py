"""Tests for U8 fal.ai/Kling I2V hero-shot engine.

fal_client and requests are mocked/injected entirely — these tests never hit the
network and pass without those packages installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make src/ importable without installing the package.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autohdr_v2v.render import i2v_fal  # noqa: E402
from autohdr_v2v.render.base import Renderer  # noqa: E402
from autohdr_v2v.render.i2v_fal import (  # noqa: E402
    NEGATIVE_PROMPT,
    FalKlingRenderer,
    I2VRenderError,
    prompt_for,
)
from autohdr_v2v.stylespec import Shot  # noqa: E402


def test_status_name_recognizes_fal_dataclass_status():
    # Regression: fal_client returns Completed/InProgress/Queued dataclasses with
    # no .name/.status string; the poller must still detect completion by class.
    class Completed:  # mimics fal_client.Completed
        pass

    class InProgress:
        pass

    assert i2v_fal._status_name(Completed()) == "COMPLETED"
    assert i2v_fal._status_name(InProgress()) == "INPROGRESS"
    # enum/string-style status still honored
    class E:
        name = "completed"

    assert i2v_fal._status_name(E()) == "COMPLETED"


# --------------------------------------------------------------------------- #
# Fakes                                                                        #
# --------------------------------------------------------------------------- #


class _FakeHandle:
    """Fake fal job handle: yields the given status sequence, then a result."""

    def __init__(self, statuses, result):
        self._statuses = list(statuses)
        self._result = result
        self.status_calls = 0

    def status(self):
        self.status_calls += 1
        # Repeat the last status once exhausted.
        idx = min(self.status_calls - 1, len(self._statuses) - 1)
        return self._statuses[idx]

    def get(self):
        return self._result


class _FakeFalClient:
    """Fake fal_client module with the submit/upload/status surface."""

    def __init__(self, statuses=("COMPLETED",), result=None):
        self._statuses = statuses
        self._result = result or {"video": {"url": "https://fal.test/clip.mp4"}}
        self.uploaded = []
        self.submitted = []

    def upload_file(self, path):
        self.uploaded.append(path)
        return f"https://fal.test/uploaded/{Path(path).name}"

    def submit(self, model, arguments):
        self.submitted.append((model, arguments))
        return _FakeHandle(self._statuses, self._result)


class _FakeRequestsResponse:
    def __init__(self, content=b"CLIPBYTES"):
        self.content = content

    def raise_for_status(self):
        return None


class _FakeRequests:
    def __init__(self):
        self.get_urls = []

    def get(self, url):
        self.get_urls.append(url)
        return _FakeRequestsResponse()


@pytest.fixture
def fake_requests(monkeypatch):
    """Inject a fake `requests` module so the lazy import resolves to it."""
    fake = _FakeRequests()
    monkeypatch.setitem(sys.modules, "requests", fake)
    return fake


def _shot(movement="orbit", duration=5.0):
    return Shot(room_type="living", movement_type=movement, duration_s=duration)


# --------------------------------------------------------------------------- #
# prompt_for                                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "movement", ["orbit", "reveal", "fire_water", "sky_hyperlapse"]
)
def test_prompt_for_returns_nonempty_template(movement):
    prompt = prompt_for(movement)
    assert isinstance(prompt, str)
    assert prompt.strip()


def test_prompt_for_unknown_movement_raises():
    with pytest.raises(I2VRenderError):
        prompt_for("dolly_in")


# --------------------------------------------------------------------------- #
# Protocol conformance                                                         #
# --------------------------------------------------------------------------- #


def test_satisfies_renderer_protocol():
    r = FalKlingRenderer(client=_FakeFalClient())
    assert isinstance(r, Renderer)


# --------------------------------------------------------------------------- #
# Happy path                                                                   #
# --------------------------------------------------------------------------- #


def test_happy_path_yields_clip_file(tmp_path, fake_requests):
    client = _FakeFalClient(statuses=("IN_PROGRESS", "COMPLETED"))
    r = FalKlingRenderer(
        client=client, out_dir=tmp_path / "clips", poll_interval_s=0
    )
    start = tmp_path / "frame.png"
    start.write_bytes(b"img")

    out = r.render_shot(_shot("orbit"), str(start))

    assert Path(out).exists()
    assert Path(out).read_bytes() == b"CLIPBYTES"
    assert fake_requests.get_urls == ["https://fal.test/clip.mp4"]


# --------------------------------------------------------------------------- #
# Edge: upload precedes submission                                             #
# --------------------------------------------------------------------------- #


def test_start_frame_uploaded_before_submit(tmp_path, fake_requests):
    client = _FakeFalClient()
    r = FalKlingRenderer(client=client, out_dir=tmp_path, poll_interval_s=0)
    start = tmp_path / "graded.png"
    start.write_bytes(b"img")

    r.render_shot(_shot("reveal"), str(start))

    # Upload happened, with the local path.
    assert client.uploaded == [str(start)]
    # And submission used the uploaded (public) URL, not the local path.
    _model, args = client.submitted[0]
    assert args["image_url"] == f"https://fal.test/uploaded/{start.name}"


# --------------------------------------------------------------------------- #
# Edge: negative prompt + duration passed through                             #
# --------------------------------------------------------------------------- #


def test_request_carries_negative_prompt_and_duration(tmp_path, fake_requests):
    client = _FakeFalClient()
    r = FalKlingRenderer(
        client=client, aspect_ratio="9:16", out_dir=tmp_path, poll_interval_s=0
    )
    start = tmp_path / "f.png"
    start.write_bytes(b"img")

    r.render_shot(_shot("sky_hyperlapse", duration=6.0), str(start))

    model, args = client.submitted[0]
    assert model == i2v_fal.DEFAULT_MODEL
    assert args["negative_prompt"] == NEGATIVE_PROMPT == "blur, distort, shaky"
    # Kling only accepts '5' or '10'; 6.0s snaps to '5'.
    assert args["duration"] == "5"
    assert args["aspect_ratio"] == "9:16"
    assert args["prompt"] == prompt_for("sky_hyperlapse")


def test_kling_duration_snaps_to_valid_values():
    assert i2v_fal._kling_duration(4.0) == "5"
    assert i2v_fal._kling_duration(5.0) == "5"
    assert i2v_fal._kling_duration(7.5) == "5"
    assert i2v_fal._kling_duration(8.0) == "10"
    assert i2v_fal._kling_duration(10.0) == "10"


# --------------------------------------------------------------------------- #
# Error: failure / timeout surface clearly                                     #
# --------------------------------------------------------------------------- #


def test_api_failure_raises_clearly(tmp_path):
    class _BoomClient:
        def upload_file(self, path):
            raise RuntimeError("network down")

    r = FalKlingRenderer(client=_BoomClient(), out_dir=tmp_path)
    start = tmp_path / "f.png"
    start.write_bytes(b"img")

    with pytest.raises(I2VRenderError) as exc:
        r.render_shot(_shot("orbit"), str(start))
    assert "network down" in str(exc.value)


def test_job_failed_status_raises(tmp_path):
    client = _FakeFalClient(statuses=("IN_PROGRESS", "FAILED"))
    r = FalKlingRenderer(client=client, out_dir=tmp_path, poll_interval_s=0)
    start = tmp_path / "f.png"
    start.write_bytes(b"img")

    with pytest.raises(I2VRenderError) as exc:
        r.render_shot(_shot("orbit"), str(start))
    assert "FAILED" in str(exc.value)


def test_timeout_raises_clearly(tmp_path):
    # Never reaches COMPLETED; deadline is immediate.
    client = _FakeFalClient(statuses=("IN_PROGRESS",))
    r = FalKlingRenderer(
        client=client, out_dir=tmp_path, poll_interval_s=0, poll_timeout_s=0
    )
    start = tmp_path / "f.png"
    start.write_bytes(b"img")

    with pytest.raises(I2VRenderError) as exc:
        r.render_shot(_shot("orbit"), str(start))
    assert "timed out" in str(exc.value)
