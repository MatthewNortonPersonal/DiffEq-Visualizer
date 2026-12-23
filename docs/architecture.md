# Architecture Notes

## Equation model

All supported equation forms reduce to a first-order ODE system in a state
vector. For 2D second-order motion the state is `(x, y, vx, vy)`:

- **Scalar second-order** (`y'' + 2y' = y`): state is really `(y, v)`;
  rendered on one axis or treated as a 1D phase portrait embedded in 2D.
- **Coupled vector field** (`x' = f(x, y)`, `y' = g(x, y)`): first-order
  already; no velocity component needed unless the field itself is
  second-order (then state is `(x, y, vx, vy)` with `vx' = f(...)`,
  `vy' = g(...)`).
- **Separate independent ODEs**: state is the concatenation of two
  independent 2-state systems, one per axis, stepped by the same
  integrator but with zero coupling in the Jacobian.

`equations.py` will expose builder functions that take human-readable
coefficients/callables and return a single `derivative(t, state) -> d(state)/dt`
function matching the shape `scipy.integrate.solve_ivp` (and a hand-rolled
RK4 stepper) expect.

## Renderer interface

`app.py` depends only on the `Renderer` ABC in `renderers/base.py`, never
on `matplotlib` or `pygame` directly. This was chosen over committing to a
single backend because:

- matplotlib is better for static export (GIF/MP4) and already-familiar
  plotting idioms (axes, colorbars, streamlines for the vector field
  background).
- pygame is better for a responsive, high-particle-count real-time loop
  and future interactivity (click to seed particles, pan/zoom).

`cli.py` is the only place that imports a concrete renderer module and
wires it into `app.py`, so adding a third backend later only means adding
one new file under `renderers/` plus one branch in `cli.py`.
