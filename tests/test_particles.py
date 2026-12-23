"""Tests for particle seeding/state updates in diffeq_visualizer.particles."""

import numpy as np
import pytest

from diffeq_visualizer.equations import scalar_second_order, separate_second_order
from diffeq_visualizer.particles import ParticleField, seed_grid, seed_random


def test_seed_grid_shape_and_bounds():
    system = scalar_second_order(a=1, b=0, c=1)
    state = seed_grid(system, bounds=(-1.0, 1.0, -2.0, 2.0), n_per_axis=5)
    assert state.shape == (25, 2)
    ix, iy = system.position_indices
    assert state[:, ix].min() == pytest.approx(-1.0)
    assert state[:, ix].max() == pytest.approx(1.0)
    assert state[:, iy].min() == pytest.approx(-2.0)
    assert state[:, iy].max() == pytest.approx(2.0)


def test_seed_grid_respects_position_indices_for_separate_system():
    system = separate_second_order(x_coeffs=(1, 0, 1), y_coeffs=(1, 0, 1))
    state = seed_grid(system, bounds=(0.0, 1.0, 0.0, 1.0), n_per_axis=3)
    assert state.shape == (9, 4)
    ix, iy = system.position_indices  # (0, 2) for separate_second_order
    assert ix == 0 and iy == 2
    # non-position (velocity) columns should default to zero
    assert np.all(state[:, 1] == 0)
    assert np.all(state[:, 3] == 0)


def test_seed_random_within_bounds_and_reproducible_with_rng():
    system = scalar_second_order(a=1, b=0, c=1)
    rng = np.random.default_rng(42)
    state = seed_random(system, bounds=(-3.0, 3.0, -1.0, 1.0), n=50, rng=rng)
    assert state.shape == (50, 2)
    assert state[:, 0].min() >= -3.0 and state[:, 0].max() <= 3.0
    assert state[:, 1].min() >= -1.0 and state[:, 1].max() <= 1.0

    state_again = seed_random(
        system, bounds=(-3.0, 3.0, -1.0, 1.0), n=50, rng=np.random.default_rng(42)
    )
    assert np.allclose(state, state_again)


def test_particle_field_positions_and_update_without_trails():
    system = scalar_second_order(a=1, b=0, c=1)
    state = np.array([[1.0, 0.0], [0.0, 1.0]])
    field = ParticleField(system=system, state=state)

    assert field.n_particles == 2
    assert np.allclose(field.positions, state)

    new_state = state + 1.0
    field.update(new_state)
    assert np.allclose(field.state, new_state)
    assert np.allclose(field.positions, new_state)

    with pytest.raises(ValueError):
        field.trail_array()


def test_particle_field_records_bounded_trail_history():
    system = scalar_second_order(a=1, b=0, c=1)
    state = np.array([[1.0, 0.0]])
    field = ParticleField(system=system, state=state, trail_length=3)

    for i in range(1, 5):
        field.update(state + i)

    trails = field.trail_array()
    # maxlen=3 means only the 3 most recent frames are kept
    assert trails.shape == (3, 1, 2)
    assert np.allclose(trails[-1], field.positions)
