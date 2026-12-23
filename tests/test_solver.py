"""Tests for the step-by-step and batch integrators in diffeq_visualizer.solver."""

import numpy as np
import pytest

from diffeq_visualizer.equations import scalar_second_order
from diffeq_visualizer.solver import Stepper, rk4_step, solve_trajectory


def test_rk4_step_matches_harmonic_oscillator_analytic_solution():
    system = scalar_second_order(a=1, b=0, c=1)  # y'' + y = 0 -> y(t) = cos(t)
    state = np.array([1.0, 0.0])  # y=1, v=0
    dt = 0.01
    t = 0.0
    n_steps = int(round(np.pi / dt))
    for _ in range(n_steps):
        state = rk4_step(system, t, state, dt)
        t += dt
    assert np.allclose(state, [np.cos(t), -np.sin(t)], atol=1e-4)


def test_rk4_step_is_vectorized_over_batch():
    system = scalar_second_order(a=1, b=0, c=1)
    state = np.array([[1.0, 0.0], [0.0, 1.0]])
    new_state = rk4_step(system, 0.0, state, 0.01)
    assert new_state.shape == (2, 2)


def test_stepper_more_substeps_is_more_accurate():
    system = scalar_second_order(a=1, b=0, c=1)
    state0 = np.array([1.0, 0.0])

    coarse = Stepper(system=system, dt=0.1, substeps=1)
    fine = Stepper(system=system, dt=0.1, substeps=10)

    coarse_result = coarse.step(state0.copy())
    fine_result = fine.step(state0.copy())

    analytic = np.array([np.cos(0.1), -np.sin(0.1)])
    assert np.linalg.norm(fine_result - analytic) <= np.linalg.norm(coarse_result - analytic)
    assert fine.t == pytest.approx(0.1)


def test_stepper_positions_extracts_configured_indices():
    system = scalar_second_order(a=1, b=0, c=1)
    stepper = Stepper(system=system, dt=0.01)
    state = np.array([[1.0, 2.0], [3.0, 4.0]])
    positions = stepper.positions(state)
    assert np.allclose(positions, state)  # position_indices == (0, 1) here


def test_solve_trajectory_returns_expected_shapes_and_accuracy():
    system = scalar_second_order(a=1, b=0, c=1)
    state0 = np.array([1.0, 0.0])
    t, states = solve_trajectory(system, state0, (0.0, np.pi), n_points=50)
    assert t.shape == (50,)
    assert states.shape == (50, 2)
    assert states[-1, 0] == pytest.approx(-1.0, abs=1e-3)  # cos(pi) == -1
