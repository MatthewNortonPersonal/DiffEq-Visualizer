"""Tests for the three equation forms in diffeq_visualizer.equations."""

import numpy as np
import pytest

from diffeq_visualizer.equations import (
    scalar_second_order,
    separate_second_order,
    vector_field_second_order,
)


def test_scalar_second_order_derivative():
    # y'' + 2y' - y = 0  =>  a=1, b=2, c=-1
    system = scalar_second_order(a=1, b=2, c=-1)
    state = np.array([3.0, 4.0])  # y=3, v=4
    dstate = system.derivative(0.0, state)
    assert dstate.shape == (2,)
    # dy = v = 4
    # dv = -(b*v + c*y)/a = -(2*4 + (-1)*3)/1 = -(8-3) = -5
    assert np.allclose(dstate, [4.0, -5.0])
    assert system.position_indices == (0, 1)
    assert system.state_dim == 2


def test_scalar_second_order_batched():
    system = scalar_second_order(a=1, b=2, c=-1)
    state = np.array([[3.0, 4.0], [0.0, 1.0]])
    dstate = system.derivative(0.0, state)
    assert dstate.shape == (2, 2)
    assert np.allclose(dstate[1], [1.0, -2.0])


def test_scalar_second_order_rejects_zero_a():
    with pytest.raises(ValueError):
        scalar_second_order(a=0, b=1, c=1)


def test_vector_field_second_order_derivative():
    # x'' = -y, y'' = x  (simple rotational coupling)
    system = vector_field_second_order(
        fx=lambda t, x, y, vx, vy: -y,
        fy=lambda t, x, y, vx, vy: x,
    )
    state = np.array([1.0, 2.0, 0.5, -0.5])  # x, y, vx, vy
    dstate = system.derivative(0.0, state)
    assert np.allclose(dstate, [0.5, -0.5, -2.0, 1.0])
    assert system.position_indices == (0, 1)
    assert system.state_dim == 4


def test_separate_second_order_is_uncoupled():
    system = separate_second_order(x_coeffs=(1, 0, -1), y_coeffs=(1, 4, 0))
    # x'' = x (a=1,b=0,c=-1), y'' = -4y' (a=1,b=4,c=0)
    state = np.array([2.0, 0.0, 0.0, 3.0])  # x, vx, y, vy
    dstate = system.derivative(0.0, state)
    # dx=vx=0, dvx=-(0*0+(-1)*2)/1=2, dy=vy=3, dvy=-(4*3+0*0)/1=-12
    assert np.allclose(dstate, [0.0, 2.0, 3.0, -12.0])
    assert system.position_indices == (0, 2)


def test_separate_second_order_rejects_zero_leading_coeff():
    with pytest.raises(ValueError):
        separate_second_order(x_coeffs=(0, 1, 1), y_coeffs=(1, 1, 1))
