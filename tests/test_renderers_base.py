"""Tests for the Renderer interface in diffeq_visualizer.renderers.base."""

import pytest

from diffeq_visualizer.renderers.base import Renderer


def test_renderer_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        Renderer()


def test_renderer_subclass_must_implement_all_methods():
    class Incomplete(Renderer):
        def setup(self, bounds):
            pass

    with pytest.raises(TypeError):
        Incomplete()


def test_renderer_subclass_with_all_methods_is_instantiable():
    class Complete(Renderer):
        def setup(self, bounds):
            self.bounds = bounds

        def draw(self, positions):
            self.last_positions = positions

        def run(self, update_fn):
            positions = update_fn()
            self.draw(positions)

    renderer = Complete()
    renderer.setup((0, 1, 0, 1))
    renderer.run(lambda: [(0.0, 0.0)])
    assert renderer.last_positions == [(0.0, 0.0)]
