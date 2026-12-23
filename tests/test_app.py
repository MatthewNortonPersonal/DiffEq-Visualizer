"""Tests for the orchestration helpers in diffeq_visualizer.app."""

import numpy as np
import pytest

from diffeq_visualizer.app import build_update_fn, seed_particle_field
from diffeq_visualizer.config import SimulationConfig
from diffeq_visualizer.equations import scalar_second_order
from diffeq_visualizer.solver import Stepper


def test_seed_particle_field_grid_mode():
    system = scalar_second_order(a=1, b=0, c=1)
    config = SimulationConfig(seed_mode="grid", n_per_axis=4, bounds=(-1.0, 1.0, -1.0, 1.0))
    field = seed_particle_field(system, config)
    assert field.n_particles == 16
    assert field.positions.shape == (16, 2)


def test_seed_particle_field_random_mode_is_reproducible_with_seed():
    system = scalar_second_order(a=1, b=0, c=1)
    config = SimulationConfig(
        seed_mode="random", n_particles=10, bounds=(-1.0, 1.0, -1.0, 1.0), seed=7
    )
    field_a = seed_particle_field(system, config)
    field_b = seed_particle_field(system, config)
    assert np.allclose(field_a.state, field_b.state)


def test_seed_particle_field_rejects_unknown_mode():
    system = scalar_second_order(a=1, b=0, c=1)
    config = SimulationConfig(seed_mode="bogus")
    with pytest.raises(ValueError):
        seed_particle_field(system, config)


def test_build_update_fn_advances_field_and_returns_positions():
    system = scalar_second_order(a=1, b=0, c=1)  # y'' + y = 0
    config = SimulationConfig(
        seed_mode="grid", n_per_axis=2, bounds=(-1.0, 1.0, -1.0, 1.0), dt=0.01, substeps=1
    )
    field = seed_particle_field(system, config)
    stepper = Stepper(system=system, dt=config.dt, substeps=config.substeps)
    update = build_update_fn(field, stepper)

    initial_positions = field.positions.copy()
    new_positions = update()

    assert new_positions.shape == initial_positions.shape
    assert not np.allclose(new_positions, initial_positions)
    assert np.allclose(field.positions, new_positions)
    assert stepper.t == pytest.approx(config.dt)


def test_build_update_fn_records_trail_when_enabled():
    system = scalar_second_order(a=1, b=0, c=1)
    config = SimulationConfig(
        seed_mode="grid", n_per_axis=2, bounds=(-1.0, 1.0, -1.0, 1.0), trail_length=3
    )
    field = seed_particle_field(system, config)
    stepper = Stepper(system=system, dt=config.dt, substeps=config.substeps)
    update = build_update_fn(field, stepper)

    for _ in range(3):
        update()

    trails = field.trail_array()
    assert trails.shape[0] == 3
    assert trails.shape[1:] == (4, 2)
