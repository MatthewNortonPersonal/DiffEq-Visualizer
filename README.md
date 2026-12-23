# DiffEq Visualizer

A 2D visualizer for second-order differential equations. Dots ("particles")
are seeded across the plane and animated forward in time according to a
user-defined differential equation, showing the flow/phase portrait of the
system.

## Supported equation forms

The visualizer works with any system that can be reduced to a first-order
ODE in state `(x, y, vx, vy)` (or a subset thereof). Three common cases are
supported out of the box:

- **Scalar second-order ODE**, e.g. `y'' + 2y' = y`. Internally rewritten as
  the first-order system `y' = v`, `v' = y - 2v`.
- **Coupled vector field**, e.g. `x' = f(x, y)`, `y' = g(x, y)` — a true 2D
  vector ODE where the two components depend on each other.
- **Separate independent ODEs**, e.g. `x`'s motion governed by one
  second-order equation and `y`'s motion governed by a different,
  unrelated second-order equation.

## Project layout

```
DiffEq Visualizer/
├── README.md
├── pyproject.toml          # package metadata + dependencies
├── .gitignore
├── src/
│   └── diffeq_visualizer/
│       ├── __init__.py
│       ├── equations.py     # defines ODE systems (the three cases above) as state -> derivative functions
│       ├── solver.py        # wraps numerical integration (step-by-step, for real-time animation)
│       ├── particles.py     # particle/dot state: positions, velocities, trails
│       ├── config.py        # SimulationConfig / RenderConfig dataclasses
│       ├── app.py           # ties solver + particles + renderer together, owns the main loop
│       ├── cli.py           # command-line entry point
│       └── renderers/
│           ├── __init__.py
│           ├── base.py                 # Renderer interface (ABC) that all backends implement
│           ├── matplotlib_renderer.py  # matplotlib.animation-based backend
│           └── pygame_renderer.py      # pygame-based real-time backend
├── examples/
│   ├── damped_oscillator.py     # y'' + 2y' = y
│   ├── vector_field_example.py  # coupled (x', y') = F(x, y)
│   └── separate_xy_example.py   # independent 2nd-order ODEs for x and y
├── tests/
│   ├── test_equations.py
│   ├── test_solver.py
│   └── test_particles.py
└── docs/
    └── architecture.md   # notes on the equation model and renderer interface
```

### Why this layout?

- **`equations.py` is backend-agnostic.** It only produces derivative
  functions (`state -> d(state)/dt`); it knows nothing about rendering or
  integration method. This is what lets the same equation definition drive
  either renderer.
- **`renderers/base.py` defines a small interface** (something like
  `setup(bounds)`, `draw(positions)`, `run(update_fn)`) that both the
  Matplotlib and Pygame backends implement. `app.py` depends only on that
  interface, so swapping backends is a one-line change in `cli.py`.
- **`solver.py` is decoupled from the equation definitions** so new
  integration schemes (RK4, `solve_ivp`, semi-implicit Euler for stability
  in animations) can be swapped without touching equation or rendering code.
- **`examples/` mirrors the three supported equation forms** directly, so
  there's always a runnable reference for each case.

## Numerical integration approach

`solver.py` separates two different integration needs, and uses a
different method for each.

### Live animation: fixed-step, vectorized RK4

Every frame, the renderer needs the next position of *every* particle at
once, on a predictable cadence. `Stepper.step()` advances the whole batch
by calling classic 4th-order Runge-Kutta (`rk4_step`) directly against
`ODESystem.derivative`, which is already vectorized over a leading batch
axis — so one Python call advances all particles with no per-particle
loop. `Stepper` also decouples the *physics* timestep from the *render*
timestep: each call to `step()` can run several small RK4 substeps
internally (`dt / substeps` each) so numerical stability doesn't depend on
whatever frame rate the backend happens to achieve.

**Alternatives considered, and why they were rejected for this role:**

- **Explicit (forward) Euler.** The simplest possible method, but only
  first-order accurate. For oscillatory/lightly-damped systems — exactly
  the kind of equation this project is built around, e.g. `y'' + 2y' = y`
  or a plain harmonic oscillator — Euler visibly leaks or adds energy
  over time, so dots spiral in or out when the true solution doesn't.
  That's a correctness bug you can *see*, which defeats the purpose of a
  visualizer.
- **Semi-implicit (symplectic) Euler.** Still first-order in accuracy,
  but exactly conserves energy on average for conservative systems
  (undamped oscillators), so orbits stay bounded over long runs instead
  of slowly drifting. It's a reasonable alternative and worth revisiting
  if we add purely conservative systems where long-run energy drift
  matters more than per-step accuracy. We didn't start there because most
  of the target equations (anything with a damping term) aren't
  conservative anyway, and RK4's much higher per-step accuracy matters
  more broadly across the three equation families this project supports.
- **Driving `scipy.integrate.solve_ivp` directly, once per frame.**
  `solve_ivp` is adaptive-step and designed to integrate *one* trajectory
  from `t0` to `t1`, choosing its own internal step sizes for accuracy.
  That's a mismatch for a shared animation clock: we want every particle
  to land on the same simulation time each frame, driven by one cheap,
  predictable vectorized call — not N independent adaptive solves (one
  per particle, since `solve_ivp` isn't built for a particle batch)
  fighting our frame timing every frame. Its adaptive machinery is also
  pure overhead when we already know a fixed small `dt` keeps RK4
  accurate enough.

RK4 was chosen as the default because it gets a large accuracy
improvement over Euler (4th-order vs. 1st-order error) for a similarly
simple, fully vectorizable implementation, and it's stable enough at
reasonable timesteps for the linear systems this project targets.

### Static trajectories: `scipy.integrate.solve_ivp`

For anything that *isn't* the live per-frame loop — a reference trail
behind a dot, or a precomputed phase-portrait curve — `solve_trajectory`
wraps `solve_ivp` directly. Here, the mismatch above disappears: we're
integrating a single initial condition over a fixed span once, so
adaptive step-size control is exactly what we want (better accuracy
where the solution changes quickly, less wasted work where it doesn't),
and there's no shared frame clock to stay in lockstep with.

## Setup

```bash
# core dependencies (numpy, scipy) always required
pip install -e .

# pick one or both animation backends
pip install -e ".[matplotlib]"
pip install -e ".[pygame]"
pip install -e ".[all]"   # both backends + dev tools
```

## Status

The full scaffold is implemented and tested (38 tests): equation
builders, the RK4 solver, particle seeding/trails, config, both
renderers, and the CLI/examples. All three equation forms run
end-to-end with either backend:

```bash
python -m diffeq_visualizer.cli damped-oscillator
python -m diffeq_visualizer.cli vector-field --backend pygame
python -m diffeq_visualizer.cli separate-xy

python examples/damped_oscillator.py
python examples/vector_field_example.py
python examples/separate_xy_example.py
```
