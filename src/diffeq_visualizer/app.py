"""
Orchestration layer: ties together an ODESystem, the Stepper, a
ParticleField, and a chosen Renderer (see renderers/base.py) into one
running simulation. Depends only on the Renderer interface, never a
specific backend, so cli.py can swap backends freely.
"""

from __future__ import annotations

import numpy as np

from .config import SimulationConfig
from .equations import ODESystem
from .particles import ParticleField, seed_grid, seed_random
from .renderers.base import Renderer, UpdateFn
from .solver import Stepper


def seed_particle_field(system: ODESystem, config: SimulationConfig) -> ParticleField:
    """Build the initial ParticleField according to `config.seed_mode`."""
    if config.seed_mode == "grid":
        state = seed_grid(system, config.bounds, config.n_per_axis)
    elif config.seed_mode == "random":
        rng = np.random.default_rng(config.seed)
        state = seed_random(system, config.bounds, config.n_particles, rng=rng)
    else:
        raise ValueError(f"unknown seed_mode: {config.seed_mode!r}")
    return ParticleField(system=system, state=state, trail_length=config.trail_length)


def build_update_fn(field: ParticleField, stepper: Stepper) -> UpdateFn:
    """Return a zero-arg callable that advances `field` by one frame and
    returns its new (x, y) positions — the shape `Renderer.run` expects."""

    def update() -> np.ndarray:
        field.update(stepper.step(field.state))
        return field.positions

    return update


def run_simulation(
    system: ODESystem,
    renderer: Renderer,
    sim_config: SimulationConfig | None = None,
) -> None:
    """Seed particles, build the stepper, and hand control to `renderer`.

    `renderer` is expected to already be configured (colors, fps, etc.) by
    the caller — see cli.py, which builds it from a RenderConfig.
    """
    sim_config = sim_config if sim_config is not None else SimulationConfig()

    field = seed_particle_field(system, sim_config)
    stepper = Stepper(system=system, dt=sim_config.dt, substeps=sim_config.substeps)
    update_fn = build_update_fn(field, stepper)

    renderer.setup(sim_config.bounds)
    renderer.run(update_fn)
