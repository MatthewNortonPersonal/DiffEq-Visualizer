"""
Defines ODE systems as plain state -> derivative functions.

Backend-agnostic: nothing here knows about integration method or rendering.
Will hold three families of equation builders:

- scalar second-order ODE (e.g. y'' + 2y' = y) rewritten as a first-order
  system in (y, v)
- coupled 2D vector fields: (x', y') = F(x, y)
- independent per-axis second-order ODEs: x and y each driven by their own,
  unrelated equation
"""
