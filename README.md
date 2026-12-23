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

Project scaffold only — equation, solver, particle, and renderer
implementations are stubbed and not yet written.
