"""
Configuration dataclasses shared between app.py, solver.py, particles.py,
and the renderers.

Kept as two separate, immutable dataclasses so physics settings
(SimulationConfig) and display settings (RenderConfig) can be changed
independently — e.g. swapping renderer backends never touches `dt` or
seeding, and tuning colors never touches the integrator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Bounds = tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)
SeedMode = Literal["grid", "random"]
Backend = Literal["matplotlib", "pygame"]


@dataclass(frozen=True)
class SimulationConfig:
    """Controls the physics side of the simulation (see solver.Stepper,
    particles.seed_grid / seed_random)."""

    bounds: Bounds = (-5.0, 5.0, -5.0, 5.0)
    seed_mode: SeedMode = "grid"
    n_particles: int = 400  # used when seed_mode == "random"
    n_per_axis: int = 20  # used when seed_mode == "grid" -> n_per_axis**2 particles
    dt: float = 1 / 60  # simulated seconds advanced per rendered frame
    substeps: int = 4  # internal RK4 substeps per frame; see README "Numerical integration approach"
    trail_length: int = 0  # 0 disables trail history
    seed: int | None = None  # RNG seed for seed_mode == "random", for reproducibility


@dataclass(frozen=True)
class RenderConfig:
    """Controls how the simulation is displayed; independent of physics."""

    backend: Backend = "matplotlib"
    fps: int = 60
    point_size: float = 3.0
    point_color: str = "#1f77b4"
    background_color: str = "#ffffff"
    trail_alpha: float = 0.3
    window_size: tuple[int, int] = (800, 800)
