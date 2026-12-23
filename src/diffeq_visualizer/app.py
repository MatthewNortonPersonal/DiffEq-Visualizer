"""
Orchestration layer: owns the main loop tying together the equation
system, solver, particle state, and a chosen Renderer (see
renderers/base.py). Depends only on the Renderer interface, not on any
specific backend, so the backend can be swapped at the cli.py level.
"""
