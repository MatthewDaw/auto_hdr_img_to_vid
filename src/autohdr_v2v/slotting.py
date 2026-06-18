"""U4. Shot slotting and gap-fill.

Map classified property photos onto a StyleSpec's ordered shots, preserving
shot order and never leaving a slot empty. For each shot we pick the best
unused photo of the shot's room type (highest confidence). When no photo of
that type is left we fall back deterministically:

  1. a nearest-category photo (per NEAREST_CATEGORY_GROUPS), unused, highest conf;
  2. any unused photo (so we exhaust distinct photos before repeating);
  3. a repeat of an already-used photo, preferring same/nearest room type and
     the least-repeated photo, ties broken by confidence then path.

Determinism is a hard requirement (the same input always yields the same
output): every selection is fully ordered, with photo path as the final
tie-breaker.
"""

from __future__ import annotations

from dataclasses import dataclass

from .stylespec import Shot, StyleSpec


@dataclass(frozen=True)
class PhotoClassification:
    """One classified input photo (output shape of U3)."""

    path: str
    room_type: str
    confidence: float


@dataclass(frozen=True)
class Binding:
    """One shot bound to a chosen photo.

    substituted: the photo's room_type differs from the shot's room_type
        (a nearest-category or any-photo fallback was used).
    repeated: this photo was already bound to an earlier shot.
    """

    shot: Shot
    photo_path: str
    substituted: bool
    repeated: bool


# Nearest-category groups: when a shot's room type has no photo, prefer a photo
# from the same group before reaching for an arbitrary photo.
NEAREST_CATEGORY_GROUPS: list[set[str]] = [
    {"dining", "kitchen"},
    {"primary_bed", "bath"},
    {"exterior", "aerial"},
    {"living", "entry"},
]


def _nearest_categories(room_type: str) -> list[str]:
    """Return other room types in the same nearest-category group(s)."""
    near: list[str] = []
    for group in NEAREST_CATEGORY_GROUPS:
        if room_type in group:
            for other in sorted(group):
                if other != room_type and other not in near:
                    near.append(other)
    return near


def slot_photos(
    spec: StyleSpec,
    classifications: list[PhotoClassification],
) -> list[Binding]:
    """Bind every shot in ``spec`` to a photo, filling gaps deterministically.

    Returns a list of Bindings with ``len == spec.shot_count``; no slot is ever
    empty. Raises ValueError if there are no photos to slot at all.
    """
    if not classifications:
        raise ValueError("Cannot slot shots: no photo classifications supplied.")

    photos = list(classifications)
    used_paths: set[str] = set()
    repeat_counts: dict[str, int] = {}

    def sort_key(p: PhotoClassification) -> tuple:
        # Highest confidence first, then path for determinism.
        return (-p.confidence, p.path)

    bindings: list[Binding] = []

    for shot in spec.shots:
        chosen = _pick_for_shot(shot, photos, used_paths, repeat_counts, sort_key)
        substituted = chosen.room_type != shot.room_type
        repeated = chosen.path in used_paths
        if repeated:
            repeat_counts[chosen.path] = repeat_counts.get(chosen.path, 0) + 1
        used_paths.add(chosen.path)
        bindings.append(
            Binding(
                shot=shot,
                photo_path=chosen.path,
                substituted=substituted,
                repeated=repeated,
            )
        )

    return bindings


def _pick_for_shot(
    shot: Shot,
    photos: list[PhotoClassification],
    used_paths: set[str],
    repeat_counts: dict[str, int],
    sort_key,
) -> PhotoClassification:
    """Deterministic fallback ladder for a single shot."""

    def unused(candidates: list[PhotoClassification]) -> list[PhotoClassification]:
        return [p for p in candidates if p.path not in used_paths]

    # 1. Exact room-type match, unused, best confidence.
    exact = unused([p for p in photos if p.room_type == shot.room_type])
    if exact:
        return min(exact, key=sort_key)

    # 2. Nearest-category match, unused, best confidence. Prefer closer groups
    #    in declared order.
    for near_type in _nearest_categories(shot.room_type):
        near = unused([p for p in photos if p.room_type == near_type])
        if near:
            return min(near, key=sort_key)

    # 3. Any unused photo (exhaust distinct photos before repeating).
    any_unused = unused(photos)
    if any_unused:
        return min(any_unused, key=sort_key)

    # 4. Repeat. Prefer same room type, then nearest-category, then any; within
    #    each tier prefer the least-repeated photo, then confidence, then path.
    preferred_types = [shot.room_type] + _nearest_categories(shot.room_type)

    def repeat_key(p: PhotoClassification) -> tuple:
        return (repeat_counts.get(p.path, 0),) + sort_key(p)

    for room_type in preferred_types:
        tier = [p for p in photos if p.room_type == room_type]
        if tier:
            return min(tier, key=repeat_key)

    # Any photo, least-repeated.
    return min(photos, key=repeat_key)
