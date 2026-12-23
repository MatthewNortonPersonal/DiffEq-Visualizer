"""
Defines ODE systems as plain state -> derivative functions.

Backend-agnostic: nothing here knows about integration method or
rendering. Every builder below returns an `ODESystem` whose `derivative`
is vectorized over a leading batch axis, so solver.py can step many
particles at once with a single call.

Three families of equation builders are provided:

- `scalar_second_order`: a single scalar second-order ODE (e.g.
  `y'' + 2y' = y`), visualized directly in its (y, y') phase plane.
- `vector_field_second_order`: a coupled 2D second-order vector ODE,
  `x'' = fx(...)`, `y'' = fy(...)`, where each component may depend on
  both coordinates and both velocities.
- `separate_second_order`: two independent second-order ODEs, one per
  axis, with no coupling between x and y dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

DerivativeFn = Callable[[float, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ODESystem:
    """A first-order ODE system ready for integration.

    `derivative(t, state)` must be vectorized over leading axes: given
    `state` of shape (..., state_dim) it returns an array of the same
    shape. `position_indices` names which two state components are
    plotted as a particle's (x, y) location on screen.
    """

    state_dim: int
    position_indices: tuple[int, int]
    derivative: DerivativeFn
    name: str = ""


def scalar_second_order(
    a: float, b: float, c: float, *, name: str | None = None
) -> ODESystem:
    """Build the phase-plane system for `a*y'' + b*y' + c*y = 0`.

    Rewritten as the first-order system in state `(y, v)`:
        y' = v
        v' = -(b*v + c*y) / a

    Example: `y'' + 2y' = y` (i.e. `y'' + 2y' - y = 0`) is `a=1, b=2, c=-1`.
    Dots are plotted directly in the (y, v) phase plane.
    """
    if a == 0:
        raise ValueError("a must be nonzero (equation would not be second-order)")

    def derivative(t: float, state: np.ndarray) -> np.ndarray:
        y = state[..., 0]
        v = state[..., 1]
        dy = v
        dv = -(b * v + c * y) / a
        return np.stack([dy, dv], axis=-1)

    return ODESystem(
        state_dim=2,
        position_indices=(0, 1),
        derivative=derivative,
        name=name or f"{a}*y'' + {b}*y' + {c}*y = 0",
    )


VectorComponentFn = Callable[[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def vector_field_second_order(
    fx: VectorComponentFn, fy: VectorComponentFn, *, name: str | None = None
) -> ODESystem:
    """Build a coupled 2D second-order vector system:
        x'' = fx(t, x, y, vx, vy)
        y'' = fy(t, x, y, vx, vy)

    State is `(x, y, vx, vy)`. `fx`/`fy` may depend on both coordinates
    and both velocities, which is what distinguishes this from
    `separate_second_order` below. Dots are plotted at (x, y).
    """

    def derivative(t: float, state: np.ndarray) -> np.ndarray:
        x, y, vx, vy = (state[..., i] for i in range(4))
        ax = fx(t, x, y, vx, vy)
        ay = fy(t, x, y, vx, vy)
        return np.stack([vx, vy, ax, ay], axis=-1)

    return ODESystem(
        state_dim=4,
        position_indices=(0, 1),
        derivative=derivative,
        name=name or "vector field (coupled)",
    )


def separate_second_order(
    x_coeffs: tuple[float, float, float],
    y_coeffs: tuple[float, float, float],
    *,
    name: str | None = None,
) -> ODESystem:
    """Build two independent second-order ODEs, one per axis:
        ax*x'' + bx*x' + cx*x = 0
        ay*y'' + by*y' + cy*y = 0

    with no coupling between the x and y dynamics. State is
    `(x, vx, y, vy)`; dots are plotted at (x, y).
    """
    ax, bx, cx = x_coeffs
    ay, by, cy = y_coeffs
    if ax == 0 or ay == 0:
        raise ValueError("leading coefficients must be nonzero")

    def derivative(t: float, state: np.ndarray) -> np.ndarray:
        x, vx, y, vy = (state[..., i] for i in range(4))
        dx = vx
        dvx = -(bx * vx + cx * x) / ax
        dy = vy
        dvy = -(by * vy + cy * y) / ay
        return np.stack([dx, dvx, dy, dvy], axis=-1)

    return ODESystem(
        state_dim=4,
        position_indices=(0, 2),
        derivative=derivative,
        name=name or "separate x/y (uncoupled)",
    )
