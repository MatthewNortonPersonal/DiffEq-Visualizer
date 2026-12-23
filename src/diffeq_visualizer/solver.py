"""
Numerical integration, decoupled from equation definitions and rendering.

Provides:
- `rk4_step` / `Stepper`: a fixed-step, vectorized classic RK4 integrator
  that advances a whole batch of particles in lockstep, for the live
  animation loop.
- `solve_trajectory`: a `scipy.integrate.solve_ivp`-based helper for
  precomputing one full trajectory (e.g. a trail or phase-portrait
  reference curve) to draw statically, as a separate path from the live
  stepper.

See README.md, "Numerical integration approach", for why fixed-step RK4
(with substepping) was chosen for the live loop over explicit Euler,
semi-implicit/symplectic Euler, or driving `solve_ivp` directly per frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .equations import ODESystem


def rk4_step(system: ODESystem, t: float, state: np.ndarray, dt: float) -> np.ndarray:
    """Advance `state` (shape (..., state_dim)) by one fixed RK4 step of size dt."""
    f = system.derivative
    k1 = f(t, state)
    k2 = f(t + dt / 2, state + dt / 2 * k1)
    k3 = f(t + dt / 2, state + dt / 2 * k2)
    k4 = f(t + dt, state + dt * k3)
    return state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


@dataclass
class Stepper:
    """Owns the live simulation clock and advances a batch of particles.

    Each call to `step()` performs `substeps` fixed RK4 steps of size
    `dt / substeps`, so the physics timestep used for numerical stability
    can be decoupled from the renderer's frame rate.
    """

    system: ODESystem
    dt: float
    substeps: int = 1
    t: float = 0.0

    def step(self, state: np.ndarray) -> np.ndarray:
        """Advance `state` by one frame's worth of time (`self.dt`) and
        return the new state, running `substeps` internal RK4 steps."""
        sub_dt = self.dt / self.substeps
        for _ in range(self.substeps):
            state = rk4_step(self.system, self.t, state, sub_dt)
            self.t += sub_dt
        return state

    def positions(self, state: np.ndarray) -> np.ndarray:
        """Extract the (x, y) columns to plot from a batched state array."""
        ix, iy = self.system.position_indices
        return state[..., [ix, iy]]


def solve_trajectory(
    system: ODESystem,
    state0: np.ndarray,
    t_span: tuple[float, float],
    *,
    max_step: float | None = None,
    n_points: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute one full trajectory for static display (e.g. a trail or
    phase-portrait reference curve), using scipy's adaptive `solve_ivp`.

    This integrates a single initial condition from `t_span[0]` to
    `t_span[1]` in one call and returns sampled `(t, state)` arrays. It is
    a separate path from `Stepper`, which advances many particles in
    lockstep, frame by frame, for live animation.
    """
    t_eval = np.linspace(*t_span, n_points)
    result = solve_ivp(
        system.derivative,
        t_span,
        state0,
        t_eval=t_eval,
        max_step=max_step if max_step is not None else np.inf,
    )
    if not result.success:
        raise RuntimeError(f"solve_ivp failed: {result.message}")
    return result.t, result.y.T
