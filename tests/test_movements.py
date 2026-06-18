import pytest

from autohdr_v2v.movements import (
    Engine,
    MOVEMENT_ENGINES,
    UnknownMovementError,
    engine_for,
    is_known_movement,
    movements_for_engine,
)


def test_every_movement_resolves_to_one_engine():
    for movement in MOVEMENT_ENGINES:
        assert isinstance(engine_for(movement), Engine)


def test_linear_moves_are_depth_warp():
    for m in ("dolly_in", "truck_left", "crane_up", "push_in", "slow_pan"):
        assert engine_for(m) == Engine.DEPTH_WARP


def test_occlusion_and_organic_moves_are_i2v():
    for m in ("orbit", "reveal", "fire_water", "sky_hyperlapse"):
        assert engine_for(m) == Engine.I2V


def test_unknown_movement_raises():
    assert not is_known_movement("teleport")
    with pytest.raises(UnknownMovementError, match="teleport"):
        engine_for("teleport")


def test_movements_for_engine_partitions_vocabulary():
    dw = set(movements_for_engine(Engine.DEPTH_WARP))
    i2v = set(movements_for_engine(Engine.I2V))
    assert dw.isdisjoint(i2v)
    assert dw | i2v == set(MOVEMENT_ENGINES)
