"""
Tests for cli.py argument parsing only. `main()` is never invoked here
since it hands control to a renderer's `run()`, which blocks on a GUI
event loop.
"""

from diffeq_visualizer.cli import EXAMPLES, build_parser


def test_default_args():
    args = build_parser().parse_args([])
    assert args.example == "damped-oscillator"
    assert args.backend == "matplotlib"
    assert args.bounds == [-5.0, 5.0, -5.0, 5.0]
    assert args.seed_mode == "grid"


def test_can_override_backend_and_bounds():
    args = build_parser().parse_args(
        ["damped-oscillator", "--backend", "pygame", "--bounds", "-2", "2", "-3", "3"]
    )
    assert args.backend == "pygame"
    assert args.bounds == [-2.0, 2.0, -3.0, 3.0]


def test_examples_registry_builds_valid_ode_system():
    system = EXAMPLES["damped-oscillator"]()
    assert system.state_dim == 2
    assert system.position_indices == (0, 1)


def test_examples_registry_has_all_three_equation_forms():
    assert set(EXAMPLES) == {"damped-oscillator", "vector-field", "separate-xy"}
    for build_system in EXAMPLES.values():
        system = build_system()
        assert system.state_dim in (2, 4)
        assert len(system.position_indices) == 2
