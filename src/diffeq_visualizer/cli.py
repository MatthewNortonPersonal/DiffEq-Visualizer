"""
Command-line entry point. Parses arguments (equation/example to run,
renderer backend choice, particle count, bounds, etc.) and starts app.py
with the selected Renderer implementation.
"""

from __future__ import annotations

import argparse
from typing import Callable

from .app import run_simulation
from .config import RenderConfig, SimulationConfig
from .equations import ODESystem, scalar_second_order, separate_second_order, vector_field_second_order

EXAMPLES: dict[str, Callable[[], ODESystem]] = {
    "damped-oscillator": lambda: scalar_second_order(a=1, b=2, c=-1, name="y'' + 2y' = y"),
    "vector-field": lambda: vector_field_second_order(
        fx=lambda t, x, y, vx, vy: -y - 0.1 * vx,
        fy=lambda t, x, y, vx, vy: x - 0.1 * vy,
        name="rotational spiral",
    ),
    "separate-xy": lambda: separate_second_order(
        x_coeffs=(1, 0.5, 1),
        y_coeffs=(1, 0.1, 4),
        name="separate x/y damped oscillators",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="2D differential equation dot-flow visualizer")
    parser.add_argument(
        "example", choices=sorted(EXAMPLES), default="damped-oscillator", nargs="?"
    )
    parser.add_argument("--backend", choices=["matplotlib", "pygame"], default="matplotlib")
    parser.add_argument("--seed-mode", choices=["grid", "random"], default="grid")
    parser.add_argument("--n-per-axis", type=int, default=20)
    parser.add_argument("--n-particles", type=int, default=400)
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=4,
        default=[-5.0, 5.0, -5.0, 5.0],
        metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
    )
    parser.add_argument("--dt", type=float, default=1 / 60)
    parser.add_argument("--substeps", type=int, default=4)
    parser.add_argument("--trail-length", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    system = EXAMPLES[args.example]()

    sim_config = SimulationConfig(
        bounds=tuple(args.bounds),
        seed_mode=args.seed_mode,
        n_particles=args.n_particles,
        n_per_axis=args.n_per_axis,
        dt=args.dt,
        substeps=args.substeps,
        trail_length=args.trail_length,
    )
    render_config = RenderConfig(backend=args.backend)

    if render_config.backend == "matplotlib":
        from .renderers.matplotlib_renderer import MatplotlibRenderer

        renderer = MatplotlibRenderer(
            point_size=render_config.point_size,
            point_color=render_config.point_color,
            interval_ms=int(1000 / render_config.fps),
        )
    else:
        from .renderers.pygame_renderer import PygameRenderer

        renderer = PygameRenderer(
            window_size=render_config.window_size,
            point_radius=int(render_config.point_size),
            point_color=render_config.point_color,
            background_color=render_config.background_color,
            fps=render_config.fps,
        )

    run_simulation(system, renderer, sim_config)


if __name__ == "__main__":
    main()
