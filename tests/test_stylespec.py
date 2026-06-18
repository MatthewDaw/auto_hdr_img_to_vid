import json

import pytest

from autohdr_v2v.stylespec import (
    Shot,
    StyleSpec,
    StyleSpecError,
    load_stylespec,
    parse_stylespec,
)


def _valid_raw():
    return {
        "name": "jt-ski-house",
        "song_path": "styles/song.mp3",
        "beat_cut_every_n": 2,
        "grade_ref": "styles/grade_ref.jpg",
        "fps": 24,
        "shots": [
            {"room_type": "exterior", "movement_type": "dolly_in", "duration_s": 3.0},
            {"room_type": "kitchen", "movement_type": "orbit", "duration_s": 2.5,
             "grade_ref": "styles/kitchen_ref.jpg"},
        ],
    }


def test_happy_path_loads_populated_model(tmp_path):
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(_valid_raw()), encoding="utf-8")

    spec = load_stylespec(p)

    assert isinstance(spec, StyleSpec)
    assert spec.name == "jt-ski-house"
    assert spec.shot_count == 2
    assert spec.shots[0] == Shot("exterior", "dolly_in", 3.0, None)
    assert spec.shots[1].grade_ref == "styles/kitchen_ref.jpg"
    assert spec.beat_cut_every_n == 2
    assert spec.fps == 24


def test_empty_shot_list_rejected():
    raw = _valid_raw()
    raw["shots"] = []
    with pytest.raises(StyleSpecError, match="non-empty"):
        parse_stylespec(raw)


def test_unknown_movement_type_names_the_bad_value():
    raw = _valid_raw()
    raw["shots"][0]["movement_type"] = "barrel_roll"
    with pytest.raises(StyleSpecError, match="barrel_roll"):
        parse_stylespec(raw)


def test_non_positive_duration_rejected():
    raw = _valid_raw()
    raw["shots"][0]["duration_s"] = 0
    with pytest.raises(StyleSpecError, match="positive"):
        parse_stylespec(raw)


def test_missing_required_field_rejected():
    raw = _valid_raw()
    del raw["song_path"]
    with pytest.raises(StyleSpecError, match="song_path"):
        parse_stylespec(raw)


def test_missing_file_raises_stylespec_error(tmp_path):
    with pytest.raises(StyleSpecError, match="not found"):
        load_stylespec(tmp_path / "nope.json")


def test_bad_beat_cadence_rejected():
    raw = _valid_raw()
    raw["beat_cut_every_n"] = 0
    with pytest.raises(StyleSpecError, match="beat_cut_every_n"):
        parse_stylespec(raw)
