"""U1. StyleSpec schema and loader.

The StyleSpec is the spine of the pipeline: a hand-authored, JSON-backed
description of a reference reel's style as data. Capture writes it, generation
consumes it, assembly renders it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .movements import engine_for, is_known_movement


@dataclass(frozen=True)
class Shot:
    """One ordered shot in the reel.

    room_type: which room/subject this shot wants (e.g. "kitchen", "exterior").
    movement_type: a movement-vocabulary key (see movements.py); determines the
        render engine.
    duration_s: target on-screen duration in seconds (from the reference edit).
    grade_ref: optional per-shot grade-reference image path; falls back to the
        StyleSpec-level grade_ref when None.
    """

    room_type: str
    movement_type: str
    duration_s: float
    grade_ref: str | None = None


@dataclass(frozen=True)
class StyleSpec:
    """A full, replayable style.

    name: human-readable style identifier.
    shots: ordered list of Shots (the reel's shot sequence).
    song_path: path to the track the edit is cut to.
    beat_cut_every_n: cut cadence — a cut lands every N beats.
    grade_ref: default grade-reference image for the whole reel.
    fps / aspect_ratio: output format the pipeline renders to.
    """

    name: str
    shots: list[Shot]
    song_path: str
    beat_cut_every_n: int = 4
    grade_ref: str | None = None
    fps: int = 24
    aspect_ratio: str = "16:9"

    @property
    def shot_count(self) -> int:
        return len(self.shots)


class StyleSpecError(ValueError):
    """Raised when a StyleSpec document is malformed."""


def load_stylespec(path: str | Path) -> StyleSpec:
    """Load and validate a StyleSpec from a JSON file.

    Raises StyleSpecError (a ValueError) with a clear message on any structural
    problem: missing fields, empty shot list, unknown movement type, or a
    non-positive duration.
    """
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise StyleSpecError(f"StyleSpec not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise StyleSpecError(f"StyleSpec is not valid JSON ({path}): {exc}") from exc

    return parse_stylespec(raw)


def parse_stylespec(raw: dict) -> StyleSpec:
    """Validate a parsed StyleSpec mapping and build the StyleSpec."""
    if not isinstance(raw, dict):
        raise StyleSpecError("StyleSpec root must be a JSON object.")

    for required in ("name", "shots", "song_path"):
        if required not in raw:
            raise StyleSpecError(f"StyleSpec missing required field: {required!r}")

    raw_shots = raw["shots"]
    if not isinstance(raw_shots, list) or not raw_shots:
        raise StyleSpecError("StyleSpec 'shots' must be a non-empty list.")

    shots: list[Shot] = []
    for i, rs in enumerate(raw_shots):
        if not isinstance(rs, dict):
            raise StyleSpecError(f"Shot {i} must be an object.")
        for required in ("room_type", "movement_type", "duration_s"):
            if required not in rs:
                raise StyleSpecError(f"Shot {i} missing required field: {required!r}")

        movement = rs["movement_type"]
        if not is_known_movement(movement):
            raise StyleSpecError(
                f"Shot {i} has unknown movement_type {movement!r}. "
                "See movements.py for the supported vocabulary."
            )
        # engine_for would also raise; calling it keeps the engine map authoritative.
        engine_for(movement)

        duration = rs["duration_s"]
        if not isinstance(duration, (int, float)) or duration <= 0:
            raise StyleSpecError(
                f"Shot {i} duration_s must be a positive number, got {duration!r}."
            )

        shots.append(
            Shot(
                room_type=str(rs["room_type"]),
                movement_type=str(movement),
                duration_s=float(duration),
                grade_ref=rs.get("grade_ref"),
            )
        )

    beat_cut_every_n = raw.get("beat_cut_every_n", 4)
    if not isinstance(beat_cut_every_n, int) or beat_cut_every_n < 1:
        raise StyleSpecError("beat_cut_every_n must be a positive integer.")

    fps = raw.get("fps", 24)
    if not isinstance(fps, int) or fps < 1:
        raise StyleSpecError("fps must be a positive integer.")

    return StyleSpec(
        name=str(raw["name"]),
        shots=shots,
        song_path=str(raw["song_path"]),
        beat_cut_every_n=beat_cut_every_n,
        grade_ref=raw.get("grade_ref"),
        fps=fps,
        aspect_ratio=str(raw.get("aspect_ratio", "16:9")),
    )
