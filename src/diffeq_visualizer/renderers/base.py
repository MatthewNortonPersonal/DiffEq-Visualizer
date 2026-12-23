"""
Renderer interface that every backend (matplotlib, pygame, ...) implements,
so app.py can drive any of them identically and cli.py can pick a backend
without touching simulation code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

Bounds = tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)

# Called once per frame by Renderer.run(); advances the simulation one
# step and returns the new particle positions, shape (N, 2).
UpdateFn = Callable[[], np.ndarray]


class Renderer(ABC):
    """Common interface implemented by every animation backend."""

    @abstractmethod
    def setup(self, bounds: Bounds) -> None:
        """Prepare the drawing surface/window for the given (x, y) bounds."""

    @abstractmethod
    def draw(self, positions: np.ndarray) -> None:
        """Render one frame given current particle positions, shape (N, 2)."""

    @abstractmethod
    def run(self, update_fn: UpdateFn) -> None:
        """Own the animation/event loop.

        Must call `update_fn()` once per frame to advance the simulation
        and obtain new positions, then call `self.draw(positions)`, until
        the window is closed or the backend decides to stop.
        """
