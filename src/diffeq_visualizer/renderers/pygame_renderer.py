"""
Renderer backend built on pygame, running its own real-time event/game
loop. Better suited for high particle counts and interactive controls
(pan/zoom, click-to-seed). Implements the Renderer interface defined in
base.py.
"""

from __future__ import annotations

import pygame

from .base import Bounds, Renderer, UpdateFn


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return (int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16))


class PygameRenderer(Renderer):
    def __init__(
        self,
        *,
        window_size: tuple[int, int] = (800, 800),
        point_radius: int = 3,
        point_color: str = "#1f77b4",
        background_color: str = "#ffffff",
        fps: int = 60,
    ) -> None:
        self.window_size = window_size
        self.point_radius = point_radius
        self.point_color = _hex_to_rgb(point_color)
        self.background_color = _hex_to_rgb(background_color)
        self.fps = fps
        self._screen = None
        self._clock = None
        self._bounds: Bounds | None = None

    def setup(self, bounds: Bounds) -> None:
        pygame.init()
        self._screen = pygame.display.set_mode(self.window_size)
        pygame.display.set_caption("DiffEq Visualizer")
        self._clock = pygame.time.Clock()
        self._bounds = bounds

    def _to_screen(self, positions):
        assert self._bounds is not None, "setup() must be called before drawing"
        xmin, xmax, ymin, ymax = self._bounds
        width, height = self.window_size
        xs = (positions[:, 0] - xmin) / (xmax - xmin) * width
        # Flip y: screen rows grow downward, but we want +y to point up.
        ys = height - (positions[:, 1] - ymin) / (ymax - ymin) * height
        return xs, ys

    def draw(self, positions) -> None:
        assert self._screen is not None, "setup() must be called before drawing"
        self._screen.fill(self.background_color)
        xs, ys = self._to_screen(positions)
        for x, y in zip(xs, ys):
            pygame.draw.circle(self._screen, self.point_color, (int(x), int(y)), self.point_radius)
        pygame.display.flip()

    def run(self, update_fn: UpdateFn) -> None:
        assert self._clock is not None, "setup() must be called before run()"
        running = True
        try:
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                self.draw(update_fn())
                self._clock.tick(self.fps)
        finally:
            pygame.quit()
