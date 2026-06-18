"""Tests for U3 room/subject classifier.

These tests never hit the network and never import google-genai: a fake client
is injected into every code path that would otherwise build a real one.
"""

from __future__ import annotations

import sys
import types as _types

import pytest

from autohdr_v2v import classify
from autohdr_v2v.classify import (
    ROOM_LABELS,
    ClassResult,
    classify_folder,
    classify_photo,
    parse_response,
)

CONFIDENCE_FLOOR = 0.5


class _FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModels:
    """Records the call and returns a canned response text."""

    def __init__(self, text: str) -> None:
        self._text = text
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents):
        self.calls.append({"model": model, "contents": contents})
        return _FakeResponse(self._text)


class _FakeClient:
    def __init__(self, text: str) -> None:
        self.models = _FakeModels(text)


@pytest.fixture(autouse=True)
def _stub_genai_types(monkeypatch):
    """Provide a minimal google.genai.types so classify_photo's lazy import
    works without the real SDK installed."""
    genai_pkg = _types.ModuleType("google.genai")
    types_mod = _types.ModuleType("google.genai.types")

    class _Part:
        @staticmethod
        def from_bytes(*, data, mime_type):
            return ("part", mime_type)

    types_mod.Part = _Part
    genai_pkg.types = types_mod

    google_pkg = sys.modules.get("google")
    if google_pkg is None:
        google_pkg = _types.ModuleType("google")
        monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setattr(google_pkg, "genai", genai_pkg, raising=False)
    monkeypatch.setitem(sys.modules, "google.genai", genai_pkg)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)


def _write_image(path):
    path.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-bytes")
    return path


def test_label_set_is_the_fixed_spec_set():
    assert ROOM_LABELS == (
        "exterior",
        "entry",
        "living",
        "kitchen",
        "dining",
        "primary_bed",
        "bath",
        "office",
        "detail",
        "aerial",
    )


def test_happy_path_kitchen(tmp_path):
    img = _write_image(tmp_path / "shot01.jpg")
    client = _FakeClient('{"room_type": "kitchen", "confidence": 0.92}')

    result = classify_photo(img, client=client)

    assert isinstance(result, ClassResult)
    assert result.room_type == "kitchen"
    assert result.confidence >= CONFIDENCE_FLOOR
    assert result.path == str(img)
    # The real model was never constructed; only the injected client was used.
    assert client.models.calls and client.models.calls[0]["model"]


def test_ambiguous_response_returns_valid_label_without_crashing(tmp_path):
    img = _write_image(tmp_path / "openplan.jpg")
    # No recognizable label and not valid JSON -> graceful fallback.
    client = _FakeClient("I am not sure; it could be many things.")

    result = classify_photo(img, client=client)

    assert result.room_type in ROOM_LABELS
    assert result.room_type == "detail"  # documented fallback
    assert 0.0 <= result.confidence <= 1.0


def test_prose_wrapped_label_is_still_parsed(tmp_path):
    img = _write_image(tmp_path / "bath.png")
    client = _FakeClient("This looks like a bath, fairly confident.")

    result = classify_photo(img, client=client)

    assert result.room_type == "bath"
    assert 0.0 <= result.confidence <= 1.0


def test_parse_response_handles_code_fences_and_multiword_labels():
    label, conf = parse_response(
        '```json\n{"room_type": "primary_bed", "confidence": 0.8}\n```'
    )
    assert label == "primary_bed"
    assert conf == pytest.approx(0.8)


def test_parse_response_clamps_confidence():
    label, conf = parse_response('{"room_type": "office", "confidence": 5.0}')
    assert label == "office"
    assert conf == 1.0


def test_parse_response_empty_is_fallback():
    label, conf = parse_response("")
    assert label == "detail"
    assert 0.0 <= conf <= 1.0


def test_classify_folder_one_result_per_image(tmp_path, monkeypatch):
    for name in ("a.jpg", "b.png", "c.jpeg"):
        _write_image(tmp_path / name)
    # Non-image files must be ignored.
    (tmp_path / "notes.txt").write_text("ignore me")
    (tmp_path / "song.mp3").write_bytes(b"\x00")

    # Stub per-file classify so this test is about folder enumeration, not the
    # model call.
    seen: list[str] = []

    def fake_classify_photo(path, *, client=None):
        seen.append(str(path))
        return ClassResult(path=str(path), room_type="living", confidence=0.7)

    monkeypatch.setattr(classify, "classify_photo", fake_classify_photo)

    results = classify_folder(tmp_path, client=object())

    assert len(results) == 3
    assert all(r.room_type == "living" for r in results)
    assert {p.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for p in seen} == {
        "a.jpg",
        "b.png",
        "c.jpeg",
    }


def test_classify_folder_rejects_non_directory(tmp_path):
    f = _write_image(tmp_path / "single.jpg")
    with pytest.raises(NotADirectoryError):
        classify_folder(f)
