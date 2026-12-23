"""
Example: independent per-axis second-order ODEs

    x'' + 0.5x' + x = 0   (damped oscillation in x)
    y'' + 0.1y' + 4y = 0  (lighter damping, higher frequency in y)

No coupling between the x and y dynamics. Demonstrates composing two
independent scalar ODE systems into a single 2D particle flow — the
mismatched frequencies/damping produce a decaying Lissajous-like pattern.

Run with:
    python examples/separate_xy_example.py
"""

from diffeq_visualizer.app import run_simulation
from diffeq_visualizer.config import SimulationConfig
from diffeq_visualizer.equations import separate_second_order
from diffeq_visualizer.renderers.matplotlib_renderer import MatplotlibRenderer

if __name__ == "__main__":
    system = separate_second_order(
        x_coeffs=(1, 0.5, 1),
        y_coeffs=(1, 0.1, 4),
        name="separate x/y damped oscillators",
    )
    config = SimulationConfig(
        bounds=(-3.0, 3.0, -3.0, 3.0), seed_mode="random", n_particles=150, seed=0
    )
    renderer = MatplotlibRenderer()
    run_simulation(system, renderer, config)
