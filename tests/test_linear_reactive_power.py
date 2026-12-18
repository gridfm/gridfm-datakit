"""Tests for the linear reactive power model of the aggregated-profile generator."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from gridfm_datakit.config import validate_static_config
from gridfm_datakit.generate import generate_power_flow_data_distributed
from gridfm_datakit.perturbations.load_perturbation import (
    LinearReactivePower,
    LoadScenariosFromAggProfile,
    _find_largest_scaling_factor_worker,
)
from gridfm_datakit.utils.param_handler import (
    NestedNamespace,
    get_load_scenario_generator,
)

# Inductive load, zero-Q load, capacitive load, Q-only load, no load, net injection.
_PD = np.array([100.0, 50.0, 80.0, 0.0, 0.0, -20.0])
_QD = np.array([30.0, 0.0, -10.0, 5.0, 0.0, 4.0])


def _network(
    pd: np.ndarray = _PD,
    qd: np.ndarray = _QD,
) -> SimpleNamespace:
    """Return the part of a network that load generation reads."""
    return SimpleNamespace(Pd=pd.copy(), Qd=qd.copy(), to_mpc=Mock())


def _default_config() -> dict[str, Any]:
    """Return an independent copy of the default static configuration."""
    with Path("scripts/config/default.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@pytest.fixture
def fixed_upper_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the OPF search for the scaling upper bound by a fixed value."""
    monkeypatch.setattr(
        LoadScenariosFromAggProfile,
        "find_largest_scaling_factor",
        staticmethod(
            lambda *args, **kwargs: (Mock(), SimpleNamespace(get=lambda timeout: 1.3)),
        ),
    )


def _scenarios(
    tmp_path: Path,
    model: Optional[LinearReactivePower],
    n_scenarios: int = 4000,
    seed: int = 0,
    network: Optional[SimpleNamespace] = None,
) -> np.ndarray:
    """Generate load scenarios with sigma 0.2 and global range 0.4."""
    generator = LoadScenariosFromAggProfile(
        "default",
        0.2,
        True,
        0.4,
        4.0,
        0.1,
        1.0,
        model,
    )
    return generator(
        network or _network(),
        n_scenarios,
        str(tmp_path / "load.log"),
        50,
        seed,
    )


def test_linear_model_matches_formula_without_noise(
    fixed_upper_bound: None,
    tmp_path: Path,
) -> None:
    """Without noise, Q must equal q + (a + b q/p)(p_new - p) for every load with P."""
    scenarios = _scenarios(tmp_path, LinearReactivePower(0.2, 0.3, 0.0))
    p, q = scenarios[:, :, 0], scenarios[:, :, 1]
    has_p = _PD != 0
    p0, q0 = _PD[has_p, None], _QD[has_p, None]
    expected = q0 + (0.2 + 0.3 * q0 / p0) * (p[has_p] - p0)
    np.testing.assert_allclose(q[has_p], expected, atol=1e-10)


def test_linear_model_handles_loads_without_active_power(
    fixed_upper_bound: None,
    tmp_path: Path,
) -> None:
    """A zero load must stay zero and a Q-only load must stay finite."""
    q = _scenarios(tmp_path, LinearReactivePower())[:, :, 1]
    assert np.isfinite(q).all()
    assert (q[4] == 0).all()
    assert q[3].std() > 0


def test_linear_model_stays_bounded_for_tiny_active_power(
    fixed_upper_bound: None,
    tmp_path: Path,
) -> None:
    """A load with |P| near zero must not blow up, although its Q/P is huge."""
    pd, qd = np.array([1e-12, -1e-12, 1e-300]), np.array([5.0, -5.0, 5.0])
    model = LinearReactivePower()
    scenarios = _scenarios(tmp_path, model, network=_network(pd, qd))
    q = scenarios[:, :, 1]
    assert np.isfinite(q).all()
    # P is scaled by at most u * (1 + sigma) = 1.3 * 1.2, so |f - 1| <= 0.56.
    bound = (model.base_slope * np.abs(pd) + model.tan_phi_slope * np.abs(qd)) * 0.56
    assert (np.abs(q - qd[:, None]).max(axis=1) <= bound + 1e-9).all()


def test_linear_model_noise_level_and_sign_changes(
    fixed_upper_bound: None,
    tmp_path: Path,
) -> None:
    """Noise must scale with |P|, and a zero-Q load must take both signs."""
    scenarios = _scenarios(tmp_path, LinearReactivePower(0.0, 0.0, 0.1), 8000)
    residual = scenarios[:, :, 1] - _QD[:, None]
    np.testing.assert_allclose(residual.std(axis=1), 0.1 * np.abs(_PD), rtol=0.05)

    q_zero_base = _scenarios(tmp_path, LinearReactivePower())[1, :, 1]
    assert q_zero_base.min() < 0 < q_zero_base.max()


def test_linear_model_keeps_active_power_unchanged(
    fixed_upper_bound: None,
    tmp_path: Path,
) -> None:
    """For a given seed, choosing the linear model must not change active power."""
    default = _scenarios(tmp_path, None)
    linear = _scenarios(tmp_path, LinearReactivePower())
    np.testing.assert_array_equal(default[:, :, 0], linear[:, :, 0])
    assert not np.array_equal(default[:, :, 1], linear[:, :, 1])


def test_linear_model_is_reproducible(fixed_upper_bound: None, tmp_path: Path) -> None:
    """The same seed must give the same scenarios, and another seed different ones."""
    model = LinearReactivePower()
    first = _scenarios(tmp_path, model, seed=1)
    np.testing.assert_array_equal(first, _scenarios(tmp_path, model, seed=1))
    assert not np.array_equal(first, _scenarios(tmp_path, model, seed=2))


@pytest.mark.parametrize(
    ("model", "expected_q"),
    [
        (None, _QD * 1.5),
        (LinearReactivePower(0.2, 0.3, 0.5), _QD + (0.2 * _PD + 0.3 * _QD) * 0.5),
    ],
    ids=["proportional", "linear"],
)
def test_scaling_search_uses_the_reactive_model(
    model: Optional[LinearReactivePower],
    expected_q: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The OPF search must see the noise-free reactive demand of the chosen model."""
    load = importlib.import_module("gridfm_datakit.perturbations.load_perturbation")
    solved = []

    def record(self: SimpleNamespace, path: str) -> None:
        """Keep the reactive demand passed to the solver."""
        solved.append(self.Qd.copy())

    class Net(SimpleNamespace):
        """Network stub that records what is written for the solver."""

        to_mpc = record

    julia = Mock()
    julia.run_opf.return_value = {"termination_status": "LOCALLY_SOLVED"}
    monkeypatch.setattr(load, "init_julia", Mock(return_value=julia))
    net = Net(Pd=_PD.copy(), Qd=_QD.copy())
    _find_largest_scaling_factor_worker((net, 1.5, 1.0, 1.5, True, 50, None, model))
    assert len(solved) == 1
    np.testing.assert_allclose(solved[0], expected_q)


def test_generator_rejects_linear_model_with_fixed_reactive_power() -> None:
    """The linear model contradicts change_reactive_power=False."""
    with pytest.raises(ValueError, match="requires change_reactive_power"):
        LoadScenariosFromAggProfile(
            "default",
            0.2,
            False,
            0.4,
            4.0,
            0.1,
            1.0,
            LinearReactivePower(),
        )


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        (None, None),
        ({"type": "proportional"}, None),
        ({"type": "linear"}, LinearReactivePower()),
        (
            {
                "type": "linear",
                "base_slope": 0.1,
                "tan_phi_slope": 0,
                "noise_std": 0.0,
            },
            LinearReactivePower(0.1, 0.0, 0.0),
        ),
    ],
    ids=["absent", "proportional", "linear-defaults", "linear-custom"],
)
def test_config_builds_the_reactive_model(
    section: Optional[dict[str, Any]],
    expected: Optional[LinearReactivePower],
) -> None:
    """A validated configuration must reach the generator with its parameters."""
    config = _default_config()
    if section is not None:
        config["load"]["reactive_power_model"] = section
    validated = validate_static_config(config)
    assert ("reactive_power_model" in validated["load"]) == (section is not None)
    generator = get_load_scenario_generator(NestedNamespace(**validated["load"]))
    assert generator.reactive_power_model == expected


@pytest.mark.parametrize(
    ("load_update", "message"),
    [
        ({"reactive_power_model": {"type": "quadratic"}}, "reactive_power_model"),
        (
            {"reactive_power_model": {"type": "linear", "noise_std": -0.1}},
            "noise_std: Input should be greater than or equal to 0",
        ),
        (
            {"reactive_power_model": {"type": "proportional", "base_slope": 0.2}},
            "base_slope: Extra inputs are not permitted",
        ),
        (
            {
                "reactive_power_model": {"type": "linear"},
                "change_reactive_power": False,
            },
            "requires change_reactive_power: true",
        ),
        (
            {"generator": "powergraph", "reactive_power_model": {"type": "linear"}},
            "reactive_power_model: Extra inputs are not permitted",
        ),
    ],
    ids=["type", "noise", "unused-parameter", "fixed-q", "powergraph"],
)
def test_config_rejects_invalid_reactive_models(
    load_update: dict[str, Any],
    message: str,
) -> None:
    """Invalid or contradictory sections must fail during validation."""
    config = _default_config()
    config["load"].update(load_update)
    with pytest.raises(ValueError, match=message):
        validate_static_config(config)


def test_unvalidated_unknown_model_type_is_rejected() -> None:
    """Dynamic configurations skip the schema, so the factory must check the type."""
    load = _default_config()["load"]
    load["reactive_power_model"] = {"type": "quadratic"}
    with pytest.raises(ValueError, match="must be 'proportional' or 'linear'"):
        get_load_scenario_generator(NestedNamespace(**load))


@pytest.mark.parametrize("mode", ["pf", "opf"])
def test_linear_model_generates_data_end_to_end(tmp_path: Path, mode: str) -> None:
    """The full pipeline must solve scenarios drawn from the linear model."""
    import pandas as pd

    config = _default_config()
    config["load"].update(scenarios=4, reactive_power_model={"type": "linear"})
    config["topology_perturbation"]["n_topology_variants"] = 2
    config["settings"].update(
        data_dir=str(tmp_path),
        mode=mode,
        num_processes=1,
        large_chunk_size=4,
        seed=0,
    )
    paths = generate_power_flow_data_distributed(config)
    bus = pd.read_parquet(paths["bus_data"])
    scenarios = pd.read_parquet(paths["scenarios"])
    assert bus["load_scenario_idx"].nunique() == 4
    merged = bus.merge(
        scenarios,
        left_on=["load_scenario_idx", "bus"],
        right_on=["load_scenario", "load"],
    )
    np.testing.assert_allclose(merged["Qd"], merged["q_mvar"])
