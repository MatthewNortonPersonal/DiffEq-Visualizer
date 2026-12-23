"""Tests for the SimulationConfig / RenderConfig dataclasses."""

import dataclasses

import pytest

from diffeq_visualizer.config import RenderConfig, SimulationConfig


def test_simulation_config_defaults():
    config = SimulationConfig()
    assert config.bounds == (-5.0, 5.0, -5.0, 5.0)
    assert config.seed_mode == "grid"
    assert config.dt == pytest.approx(1 / 60)
    assert config.substeps == 4
    assert config.trail_length == 0


def test_render_config_defaults():
    config = RenderConfig()
    assert config.backend == "matplotlib"
    assert config.fps == 60
    assert config.window_size == (800, 800)


def test_configs_are_immutable():
    sim_config = SimulationConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        sim_config.dt = 0.1

    render_config = RenderConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        render_config.fps = 30


def test_configs_can_be_overridden():
    config = SimulationConfig(n_per_axis=10, dt=0.02, trail_length=50)
    assert config.n_per_axis == 10
    assert config.dt == 0.02
    assert config.trail_length == 50
