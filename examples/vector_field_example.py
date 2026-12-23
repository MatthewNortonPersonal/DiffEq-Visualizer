"""
Example: coupled 2D second-order vector field

    x'' = -y - 0.1*vx
    y'' =  x - 0.1*vy

A rotational force coupled with velocity damping, producing dots that
spiral inward while orbiting. Demonstrates the "true vector ODE" case
where each acceleration component depends on both coordinates and both
velocities, distinct from two independent per-axis equations.

Run with:
    python examples/vector_field_example.py
"""

from diffeq_visualizer.app import run_simulation
from diffeq_visualizer.config import SimulationConfig
from diffeq_visualizer.equations import vector_field_second_order
from diffeq_visualizer.renderers.matplotlib_renderer import MatplotlibRenderer

if __name__ == "__main__":
    system = vector_field_second_order(
        fx=lambda t, x, y, vx, vy: -y - 0.1 * vx,
        fy=lambda t, x, y, vx, vy: x - 0.1 * vy,
        name="rotational spiral",
    )
    config = SimulationConfig(
        bounds=(-5.0, 5.0, -5.0, 5.0), seed_mode="random", n_particles=150, seed=0
    )
    renderer = MatplotlibRenderer()
    run_simulation(system, renderer, config)
