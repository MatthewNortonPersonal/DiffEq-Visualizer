"""
Tests for MatplotlibRenderer. Only `setup`/`draw` are exercised directly;
`run()` is never called here since it hands control to
`matplotlib.pyplot.show()` / FuncAnimation's event loop and would block
(or require a display) in a headless test run.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np

from diffeq_visualizer.renderers.matplotlib_renderer import MatplotlibRenderer


def test_setup_configures_axes_bounds():
    renderer = MatplotlibRenderer()
    renderer.setup((-2.0, 2.0, -3.0, 3.0))
    assert renderer._ax.get_xlim() == (-2.0, 2.0)
    assert renderer._ax.get_ylim() == (-3.0, 3.0)


def test_draw_updates_scatter_offsets():
    renderer = MatplotlibRenderer()
    renderer.setup((-1.0, 1.0, -1.0, 1.0))
    positions = np.array([[0.1, 0.2], [0.3, 0.4]])
    renderer.draw(positions)
    assert np.allclose(renderer._scatter.get_offsets(), positions)
