"""
Example: scalar second-order ODE  y'' + 2y' = y

Rewritten as the first-order system:
    y' = v
    v' = y - 2v

Seeds dots across the (y, v) phase plane and animates them flowing
according to this system.

Run with:
    python examples/damped_oscillator.py
"""

from diffeq_visualizer.app import run_simulation
from diffeq_visualizer.config import SimulationConfig
from diffeq_visualizer.equations import scalar_second_order
from diffeq_visualizer.renderers.matplotlib_renderer import MatplotlibRenderer

if __name__ == "__main__":
    system = scalar_second_order(a=1, b=2, c=-1, name="y'' + 2y' = y")
    config = SimulationConfig(bounds=(-5.0, 5.0, -5.0, 5.0), seed_mode="grid", n_per_axis=15)
    renderer = MatplotlibRenderer()
    run_simulation(system, renderer, config)
