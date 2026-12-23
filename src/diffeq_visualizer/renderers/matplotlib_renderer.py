"""
Renderer backend built on matplotlib.animation.FuncAnimation.
Good for publication-quality output and easy export to GIF/MP4.
Implements the Renderer interface defined in base.py.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from .base import Bounds, Renderer, UpdateFn


class MatplotlibRenderer(Renderer):
    def __init__(
        self,
        *,
        point_size: float = 3.0,
        point_color: str = "#1f77b4",
        interval_ms: int = 16,
    ) -> None:
        self.point_size = point_size
        self.point_color = point_color
        self.interval_ms = interval_ms
        self._fig = None
        self._ax = None
        self._scatter = None
        self._animation = None

    def setup(self, bounds: Bounds) -> None:
        xmin, xmax, ymin, ymax = bounds
        self._fig, self._ax = plt.subplots()
        self._ax.set_xlim(xmin, xmax)
        self._ax.set_ylim(ymin, ymax)
        self._ax.set_aspect("equal")
        self._scatter = self._ax.scatter([], [], s=self.point_size, c=self.point_color)

    def draw(self, positions) -> None:
        self._scatter.set_offsets(positions)

    def run(self, update_fn: UpdateFn) -> None:
        def frame(_i):
            self.draw(update_fn())
            return (self._scatter,)

        # Keep a reference on self: FuncAnimation stops if its instance is
        # garbage-collected, which would otherwise happen as soon as run()
        # returns and this local variable goes out of scope.
        self._animation = FuncAnimation(
            self._fig,
            frame,
            interval=self.interval_ms,
            blit=True,
            cache_frame_data=False,
        )
        plt.show()
