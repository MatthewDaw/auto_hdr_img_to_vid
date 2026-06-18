"""Tests for U6 Gemini grading stage.

These tests run WITHOUT google-genai installed. We stub a minimal
``google.genai.types`` module into sys.modules so grade.py's lazy imports
resolve, and inject a fake client carrying fake inline image bytes. The real
Gemini API is never contacted.
"""

from __future__ import annotations

import sys
import types as _pytypes

import pytest

from autohdr_v2v import grade


# --- Fake google.genai.types so lazy imports in grade.py resolve ------------


class _FakePart:
    def __init__(self, *, data=None, mime_type=None):
        self.data = data
        self.mime_type = mime_type

    @classmethod
    def from_bytes(cls, *, data, mime_type):
        return cls(data=data, mime_type=mime_type)


class _FakeConfig:
    def __init__(self, *, response_modalities=None):
        self.response_modalities = response_modalities


@pytest.fixture(autouse=True)
def _stub_genai_types(monkeypatch):
    """Install a fake google.genai.types module for the duration of a test."""
    google_mod = _pytypes.ModuleType("google")
    genai_mod = _pytypes.ModuleType("google.genai")
    types_mod = _pytypes.ModuleType("google.genai.types")
    types_mod.Part = _FakePart
    types_mod.GenerateContentConfig = _FakeConfig
    genai_mod.types = types_mod
    google_mod.genai = genai_mod

    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)
    yield


# --- Fake response / client -------------------------------------------------

FAKE_IMAGE_BYTES = b"\x89PNG\r\n\x1a\n-fake-graded-image-bytes"


class _Inline:
    def __init__(self, data):
        self.data = data


class _RespPart:
    def __init__(self, data):
        self.inline_data = _Inline(data)


class _Content:
    def __init__(self, parts):
        self.parts = parts


class _Candidate:
    def __init__(self, parts):
        self.content = _Content(parts)


class _Response:
    def __init__(self, image_bytes):
        self.candidates = [_Candidate([_RespPart(image_bytes)])]


class _Models:
    def __init__(self, response=None, raises=None):
        self._response = response
        self._raises = raises
        self.calls = []

    def generate_content(self, *, model, config, contents):
        self.calls.append({"model": model, "config": config, "contents": contents})
        if self._raises is not None:
            raise self._raises
        return self._response


class FakeClient:
    def __init__(self, response=None, raises=None):
        self.models = _Models(response=response, raises=raises)


# --- Helpers ----------------------------------------------------------------


def _write_png(path):
    """Write minimal bytes that grade.py reads as an image source file."""
    path.write_bytes(b"\x89PNG\r\n\x1a\nsource-photo")
    return path


# --- Tests ------------------------------------------------------------------


def test_happy_path_writes_graded_image(tmp_path):
    photo = _write_png(tmp_path / "photo.png")
    out = tmp_path / "out" / "graded.png"
    client = FakeClient(response=_Response(FAKE_IMAGE_BYTES))

    result = grade.grade_photo(
        photo, out, grade_prompt="warm cinematic ski-house grade", client=client
    )

    assert result == str(out)
    assert out.exists()
    assert out.read_bytes() == FAKE_IMAGE_BYTES
    # IMAGE modality was requested.
    cfg = client.models.calls[0]["config"]
    assert "IMAGE" in cfg.response_modalities
    assert "TEXT" in cfg.response_modalities


def test_api_error_surfaces_clearly(tmp_path):
    photo = _write_png(tmp_path / "photo.png")
    out = tmp_path / "graded.png"
    client = FakeClient(raises=RuntimeError("quota exceeded"))

    with pytest.raises(grade.GradeError) as exc:
        grade.grade_photo(photo, out, grade_prompt="grade", client=client)

    # Clear message; original error preserved; nothing written.
    assert "quota exceeded" in str(exc.value)
    assert str(photo) in str(exc.value)
    assert not out.exists()


def test_grade_ref_is_included_in_contents(tmp_path):
    photo = _write_png(tmp_path / "photo.png")
    ref = _write_png(tmp_path / "ref.png")
    out = tmp_path / "graded.png"
    client = FakeClient(response=_Response(FAKE_IMAGE_BYTES))

    grade.grade_photo(
        photo,
        out,
        grade_prompt="match this look",
        grade_ref_path=ref,
        client=client,
    )

    contents = client.models.calls[0]["contents"]
    # prompt + photo part + ref part
    assert len(contents) == 3
    image_parts = [c for c in contents if isinstance(c, _FakePart)]
    assert len(image_parts) == 2
    # The reference image bytes are present in the request payload.
    payloads = {p.data for p in image_parts}
    assert ref.read_bytes() in payloads


def test_missing_image_modality_is_a_bug():
    """The setup guard treats a missing IMAGE modality as a bug (raises)."""
    # Forced off -> raises.
    with pytest.raises(grade.GradeError) as exc:
        grade._require_image_modality(["TEXT"])
    assert "IMAGE" in str(exc.value)

    with pytest.raises(grade.GradeError):
        grade._require_image_modality([])
    with pytest.raises(grade.GradeError):
        grade._require_image_modality(None)

    # Correct setup -> passes (the value grade_photo actually uses).
    grade._require_image_modality(["TEXT", "IMAGE"])


def test_grade_photo_requests_image_modality():
    """grade_photo always builds a config that includes IMAGE."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        photo = _write_png(Path(d) / "photo.png")
        out = Path(d) / "graded.png"
        client = FakeClient(response=_Response(FAKE_IMAGE_BYTES))
        grade.grade_photo(photo, out, grade_prompt="grade", client=client)
        cfg = client.models.calls[0]["config"]
        assert "IMAGE" in cfg.response_modalities


def test_no_image_part_raises(tmp_path):
    """A text-only response (no inline image) must not write a zero-byte file."""
    photo = _write_png(tmp_path / "photo.png")
    out = tmp_path / "graded.png"

    class _EmptyResp:
        candidates = []

    client = FakeClient(response=_EmptyResp())

    with pytest.raises(grade.GradeError) as exc:
        grade.grade_photo(photo, out, grade_prompt="grade", client=client)
    assert "no inline image" in str(exc.value).lower()
    assert not out.exists()
