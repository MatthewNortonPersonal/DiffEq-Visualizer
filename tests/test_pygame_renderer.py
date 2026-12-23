"""
Tests for PygameRenderer. Uses pygame's "dummy" video driver so
setup()/draw() can run headlessly (no real display, no window). `run()`
is never called since it owns an event loop that otherwise needs a real
QUIT event to stop.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from diffeq_visualizer.renderers.pygame_renderer import PygameRenderer, _hex_to_rgb


@pytest.fixture(autouse=True)
def _quit_pygame_after_test():
    yield
    pygame.quit()


def test_hex_to_rgb():
    assert _hex_to_rgb("#1f77b4") == (31, 119, 180)
    assert _hex_to_rgb("ffffff") == (255, 255, 255)


def test_setup_creates_screen_of_configured_size():
    renderer = PygameRenderer(window_size=(200, 100))
    renderer.setup((-1.0, 1.0, -1.0, 1.0))
    assert renderer._screen.get_size() == (200, 100)


def test_to_screen_maps_bounds_corners_to_window_corners():
    renderer = PygameRenderer(window_size=(200, 100))
    renderer.setup((-1.0, 1.0, -1.0, 1.0))
    positions = np.array([[-1.0, -1.0], [1.0, 1.0]])
    xs, ys = renderer._to_screen(positions)
    assert np.allclose(xs, [0, 200])
    # y is flipped: bottom of bounds (-1) maps to bottom of screen (height)
    assert np.allclose(ys, [100, 0])


def test_draw_does_not_raise():
    renderer = PygameRenderer(window_size=(100, 100))
    renderer.setup((-1.0, 1.0, -1.0, 1.0))
    positions = np.array([[0.0, 0.0], [0.5, -0.5]])
    renderer.draw(positions)
