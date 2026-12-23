"""
Numerical integration, decoupled from equation definitions and rendering.

Will provide a step-by-step integrator (for real-time animation, where the
renderer pulls one timestep at a time) as well as a batch integrator
(wrapping scipy.integrate.solve_ivp for precomputed trajectories/trails).
"""
