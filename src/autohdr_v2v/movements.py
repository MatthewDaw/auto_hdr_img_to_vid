"""U2. Movement vocabulary and engine mapping.

The vocabulary is a stable lookup that declares, for each named camera move,
which render engine handles it. It carries *only* the engine tag — depth-warp
camera-path parameters live in render/depth_warp.py and I2V prompt templates
live in render/i2v_fal.py, each keyed by movement type.
"""

from __future__ import annotations

from enum import Enum


class Engine(str, Enum):
    """Which render engine produces a movement's clip."""

    DEPTH_WARP = "depth_warp"
    I2V = "i2v"


# Smooth/linear moves render deterministically via 2.5D depth-warp.
# Moves needing genuine parallax-occlusion or organic motion route to I2V.
MOVEMENT_ENGINES: dict[str, Engine] = {
    "dolly_in": Engine.DEPTH_WARP,
    "dolly_out": Engine.DEPTH_WARP,
    "truck_left": Engine.DEPTH_WARP,
    "truck_right": Engine.DEPTH_WARP,
    "crane_up": Engine.DEPTH_WARP,
    "crane_down": Engine.DEPTH_WARP,
    "push_in": Engine.DEPTH_WARP,
    "slow_pan": Engine.DEPTH_WARP,
    "orbit": Engine.I2V,
    "reveal": Engine.I2V,
    "fire_water": Engine.I2V,
    "sky_hyperlapse": Engine.I2V,
}


class UnknownMovementError(KeyError):
    """Raised when a movement type is not in the vocabulary."""


def is_known_movement(movement_type: str) -> bool:
    return movement_type in MOVEMENT_ENGINES


def engine_for(movement_type: str) -> Engine:
    """Return the render engine for a movement type.

    Raises UnknownMovementError (a KeyError) naming the bad value.
    """
    try:
        return MOVEMENT_ENGINES[movement_type]
    except KeyError as exc:
        raise UnknownMovementError(
            f"Unknown movement_type {movement_type!r}. "
            f"Known: {sorted(MOVEMENT_ENGINES)}"
        ) from exc


def movements_for_engine(engine: Engine) -> list[str]:
    return [m for m, e in MOVEMENT_ENGINES.items() if e == engine]
