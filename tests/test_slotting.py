"""Tests for U4 shot slotting and gap-fill."""

from __future__ import annotations

from autohdr_v2v.slotting import Binding, PhotoClassification, slot_photos
from autohdr_v2v.stylespec import Shot, StyleSpec


def _spec(*room_types: str) -> StyleSpec:
    shots = [
        Shot(room_type=rt, movement_type="dolly_in", duration_s=3.0)
        for rt in room_types
    ]
    return StyleSpec(name="t", shots=shots, song_path="song.wav")


# Covers AE1 — happy path: all expected rooms bind to distinct photos.
def test_happy_path_distinct_bindings():
    spec = _spec("exterior", "living", "kitchen", "primary_bed")
    photos = [
        PhotoClassification("ext.jpg", "exterior", 0.9),
        PhotoClassification("liv.jpg", "living", 0.8),
        PhotoClassification("kit.jpg", "kitchen", 0.95),
        PhotoClassification("bed.jpg", "primary_bed", 0.7),
    ]
    bindings = slot_photos(spec, photos)

    assert len(bindings) == spec.shot_count
    assert all(isinstance(b, Binding) for b in bindings)
    assert all(b.photo_path is not None for b in bindings)
    # Each shot bound to its matching room type, all distinct, no fallback.
    assert [b.photo_path for b in bindings] == ["ext.jpg", "liv.jpg", "kit.jpg", "bed.jpg"]
    assert all(not b.substituted for b in bindings)
    assert all(not b.repeated for b in bindings)
    assert len({b.photo_path for b in bindings}) == 4


# Covers AE1 — highest confidence wins among same-room candidates.
def test_picks_highest_confidence_match():
    spec = _spec("kitchen")
    photos = [
        PhotoClassification("k1.jpg", "kitchen", 0.4),
        PhotoClassification("k2.jpg", "kitchen", 0.92),
    ]
    bindings = slot_photos(spec, photos)
    assert bindings[0].photo_path == "k2.jpg"


# Covers AE1 — gap-fill: spec expects a room the property lacks.
def test_gap_fill_no_empty_slot():
    spec = _spec("kitchen", "office", "living")
    # No office photo at all.
    photos = [
        PhotoClassification("kit.jpg", "kitchen", 0.9),
        PhotoClassification("liv.jpg", "living", 0.8),
    ]
    bindings = slot_photos(spec, photos)

    assert len(bindings) == spec.shot_count
    assert all(b.photo_path for b in bindings)  # no None / empty
    office = bindings[1]
    # Office had no exact or nearest-category match -> substituted via fallback.
    assert office.shot.room_type == "office"
    assert office.substituted is True
    assert office.photo_path in {"kit.jpg", "liv.jpg"}


# Covers AE1 — nearest-category substitution prefers a grouped room.
def test_nearest_category_substitution():
    spec = _spec("dining")
    # No dining; kitchen is dining's nearest category.
    photos = [
        PhotoClassification("kit.jpg", "kitchen", 0.9),
        PhotoClassification("ext.jpg", "exterior", 0.99),
    ]
    bindings = slot_photos(spec, photos)
    assert bindings[0].photo_path == "kit.jpg"  # nearest beats higher-conf exterior
    assert bindings[0].substituted is True


def test_more_photos_than_shots_extras_unused():
    spec = _spec("kitchen")
    photos = [
        PhotoClassification("k1.jpg", "kitchen", 0.9),
        PhotoClassification("liv.jpg", "living", 0.8),
        PhotoClassification("ext.jpg", "exterior", 0.7),
    ]
    bindings = slot_photos(spec, photos)
    assert len(bindings) == 1
    assert bindings[0].photo_path == "k1.jpg"


def test_fewer_photos_than_shots_repeats_deterministic():
    spec = _spec("kitchen", "kitchen", "kitchen")
    photos = [PhotoClassification("k1.jpg", "kitchen", 0.9)]

    b1 = slot_photos(spec, photos)
    b2 = slot_photos(spec, photos)

    assert len(b1) == 3
    assert all(b.photo_path == "k1.jpg" for b in b1)
    assert b1[0].repeated is False
    assert b1[1].repeated is True
    assert b1[2].repeated is True
    # Deterministic: same input => same output.
    assert [(b.photo_path, b.substituted, b.repeated) for b in b1] == [
        (b.photo_path, b.substituted, b.repeated) for b in b2
    ]


def test_exhausts_unused_before_repeating():
    spec = _spec("kitchen", "kitchen", "kitchen")
    photos = [
        PhotoClassification("k1.jpg", "kitchen", 0.9),
        PhotoClassification("liv.jpg", "living", 0.5),
    ]
    bindings = slot_photos(spec, photos)
    # Slot 0: exact kitchen. Slot 1: no unused kitchen -> any unused (living).
    # Slot 2: nothing unused left -> repeat, prefers kitchen room type.
    assert bindings[0].photo_path == "k1.jpg"
    assert bindings[1].photo_path == "liv.jpg"
    assert bindings[1].repeated is False
    assert bindings[2].repeated is True
    assert bindings[2].photo_path == "k1.jpg"  # repeat prefers same room type


def test_empty_classifications_raises():
    spec = _spec("kitchen")
    try:
        slot_photos(spec, [])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on empty classifications")
