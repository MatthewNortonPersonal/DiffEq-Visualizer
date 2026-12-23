"""
Particle ("dot") state management.

Holds the batched state array for all particles advanced by a
`solver.Stepper`, provides ways to seed initial conditions across a
region, and (optionally) keeps a bounded trail history of past positions
for drawing motion paths.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .equations import ODESystem


def seed_grid(
    system: ODESystem, bounds: tuple[float, float, float, float], n_per_axis: int
) -> np.ndarray:
    """Seed particles on a regular `n_per_axis` x `n_per_axis` grid over
    `bounds` = (xmin, xmax, ymin, ymax), placed in the system's position
    components. Remaining state components (e.g. velocities) default to
    zero. Returns a state array of shape (n_per_axis**2, state_dim).
    """
    xmin, xmax, ymin, ymax = bounds
    xs = np.linspace(xmin, xmax, n_per_axis)
    ys = np.linspace(ymin, ymax, n_per_axis)
    gx, gy = np.meshgrid(xs, ys)

    state = np.zeros((n_per_axis * n_per_axis, system.state_dim))
    ix, iy = system.position_indices
    state[:, ix] = gx.ravel()
    state[:, iy] = gy.ravel()
    return state


def seed_random(
    system: ODESystem,
    bounds: tuple[float, float, float, float],
    n: int,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Seed `n` particles at uniformly random positions within `bounds`.
    Remaining state components (e.g. velocities) default to zero. Returns
    a state array of shape (n, state_dim).
    """
    rng = rng if rng is not None else np.random.default_rng()
    xmin, xmax, ymin, ymax = bounds

    state = np.zeros((n, system.state_dim))
    ix, iy = system.position_indices
    state[:, ix] = rng.uniform(xmin, xmax, n)
    state[:, iy] = rng.uniform(ymin, ymax, n)
    return state


@dataclass
class ParticleField:
    """Owns the live batch of particle states and their trail history.

    `state` is advanced externally (by a `solver.Stepper`) and fed back in
    via `update()`, which also records the new positions into the trail
    buffer when `trail_length > 0`.
    """

    system: ODESystem
    state: np.ndarray
    trail_length: int = 0
    trails: deque[np.ndarray] | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        if self.trail_length > 0:
            self.trails = deque([self.positions], maxlen=self.trail_length)

    @property
    def positions(self) -> np.ndarray:
        """Current (x, y) positions, shape (n_particles, 2)."""
        ix, iy = self.system.position_indices
        return self.state[:, [ix, iy]]

    @property
    def n_particles(self) -> int:
        return self.state.shape[0]

    def update(self, new_state: np.ndarray) -> None:
        """Replace the current state (e.g. the result of `Stepper.step`)
        and, if trails are enabled, record the resulting positions."""
        self.state = new_state
        if self.trails is not None:
            self.trails.append(self.positions)

    def trail_array(self) -> np.ndarray:
        """Stack recorded trail frames into shape (frames, n_particles, 2),
        oldest first. Requires `trail_length > 0`."""
        if self.trails is None:
            raise ValueError("trail_length must be > 0 to record trails")
        return np.stack(list(self.trails), axis=0)
