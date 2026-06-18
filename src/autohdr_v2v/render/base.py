"""U5. Renderer protocol and movement router.

The router reads a shot's movement engine tag (movements.py) and dispatches to
the depth-warp or I2V renderer. When I2V is unavailable (no key/budget), it
falls back to depth-warp so the pipeline still produces a complete video.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..movements import Engine, engine_for
from ..stylespec import Shot


@runtime_checkable
class Renderer(Protocol):
    """Produces a video clip for one shot, conditioned on a graded start frame."""

    def render_shot(self, shot: Shot, start_frame_path: str) -> str:
        """Render `shot` from `start_frame_path` (a U6-graded image).

        Returns the path to the produced clip.
        """
        ...


class MovementRouter:
    """Routes each shot to the renderer its movement type maps to."""

    def __init__(
        self,
        depth_warp_renderer: Renderer,
        i2v_renderer: Renderer | None = None,
        *,
        i2v_available: bool = True,
    ) -> None:
        self._depth_warp = depth_warp_renderer
        self._i2v = i2v_renderer
        # I2V is usable only if a renderer was supplied AND it's marked available.
        self._i2v_available = i2v_available and i2v_renderer is not None

    def renderer_for(self, shot: Shot) -> Renderer:
        """Return the renderer that will handle `shot` (after fallback logic)."""
        engine = engine_for(shot.movement_type)
        if engine == Engine.I2V and self._i2v_available:
            assert self._i2v is not None
            return self._i2v
        # depth-warp engine, or I2V requested but unavailable -> fall back
        return self._depth_warp

    def render(self, shot: Shot, start_frame_path: str) -> str:
        """Render a shot via its routed (or fallback) renderer."""
        return self.renderer_for(shot).render_shot(shot, start_frame_path)
