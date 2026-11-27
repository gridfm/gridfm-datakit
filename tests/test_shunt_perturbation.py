"""Tests for the discrete shunt step perturbation and its configuration."""

import copy
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from gridfm_datakit import generate_power_flow_data
from gridfm_datakit import lightsim2grid as l2g
from gridfm_datakit.config import validate_static_config
from gridfm_datakit.network import load_net_from_file
from gridfm_datakit.perturbations.shunt_perturbation import (
    DiscreteShuntStepGenerator,
    NoShuntPerturbationGenerator,
)
from gridfm_datakit.utils.idx_bus import BS, GS
from gridfm_datakit.utils.param_handler import (
    NestedNamespace,
    initialize_shunt_generator,
)

_GRID = Path(__file__).parent / "powsybl" / "grids" / "ieee14.m"


@pytest.fixture(scope="module")
def base_net():
    return load_net_from_file(str(_GRID))


def _one(net):
    yield net


SHUNTS = [
    {"bus": 9, "bs_steps_mvar": [0.0, 10.0, 19.0]},
    {"bus": 5, "bs_steps_mvar": [-5.0, 0.0], "gs_steps_mw": [0.5, 0.0]},
]


def test_no_perturbation_yields_input_unchanged(base_net):
    net = copy.deepcopy(base_net)
    out = list(NoShuntPerturbationGenerator().generate(_one(net)))
    assert len(out) == 1
    assert out[0] is net


def test_listed_applies_every_configuration_in_order(base_net):
    gen = DiscreteShuntStepGenerator(
        base_net,
        SHUNTS,
        "listed",
        configurations=[[0, 0], [2, 1], [1, 0]],
    )
    original = base_net.buses.copy()
    out = list(gen.generate(_one(base_net)))

    assert len(out) == 3
    row9 = base_net.bus_index_mapping[9]
    row5 = base_net.bus_index_mapping[5]
    assert [n.buses[row9, BS] for n in out] == [0.0, 19.0, 10.0]
    assert [n.buses[row5, BS] for n in out] == [-5.0, 0.0, -5.0]
    assert [n.buses[row5, GS] for n in out] == [0.5, 0.0, 0.5]
    # GS of a bank without gs_steps_mw is left as it was
    assert all(n.buses[row9, GS] == original[row9, GS] for n in out)
    # the input network is not modified and the variants are independent
    np.testing.assert_array_equal(base_net.buses, original)
    assert out[0].buses is not out[1].buses
    other = np.ones(original.shape[0], dtype=bool)
    other[[row9, row5]] = False
    for n in out:
        np.testing.assert_array_equal(n.buses[other], original[other])


def test_uniform_is_seeded_and_in_range(base_net):
    gen = DiscreteShuntStepGenerator(base_net, SHUNTS, "uniform", n_shunt_variants=20)
    row9 = base_net.bus_index_mapping[9]

    np.random.seed(3)
    first = [n.buses[row9, BS] for n in gen.generate(_one(base_net))]
    np.random.seed(3)
    second = [n.buses[row9, BS] for n in gen.generate(_one(base_net))]

    assert len(first) == 20
    assert first == second
    assert set(first) <= {0.0, 10.0, 19.0}
    assert len(set(first)) > 1


def test_each_input_example_gets_its_own_variants(base_net):
    gen = DiscreteShuntStepGenerator(
        base_net,
        SHUNTS,
        "listed",
        configurations=[[0, 0], [1, 1]],
    )

    def two():
        yield copy.deepcopy(base_net)
        yield copy.deepcopy(base_net)

    assert len(list(gen.generate(two()))) == 4


@pytest.mark.parametrize(
    ("shunts", "kwargs", "match"),
    [
        ([], {"n_shunt_variants": 1}, "at least one shunt bank"),
        ([{"bus": 999, "bs_steps_mvar": [0.0]}], {"n_shunt_variants": 1}, "not a bus"),
        (
            [{"bus": 9, "bs_steps_mvar": [0.0]}, {"bus": 9, "bs_steps_mvar": [1.0]}],
            {"n_shunt_variants": 1},
            "more than once",
        ),
        ([{"bus": 9, "bs_steps_mvar": []}], {"n_shunt_variants": 1}, "non-empty"),
        (
            [{"bus": 9, "bs_steps_mvar": [0.0, 1.0], "gs_steps_mw": [0.0]}],
            {"n_shunt_variants": 1},
            "as many steps",
        ),
        (SHUNTS, {}, "n_shunt_variants >= 1"),
        (
            SHUNTS,
            {"n_shunt_variants": 1, "configurations": [[0, 0]]},
            "only used with listed",
        ),
    ],
)
def test_uniform_rejects_invalid_arguments(base_net, shunts, kwargs, match):
    with pytest.raises(ValueError, match=match):
        DiscreteShuntStepGenerator(base_net, shunts, "uniform", **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "non-empty configurations"),
        ({"configurations": [[0, 0]], "n_shunt_variants": 2}, "only used with uniform"),
        ({"configurations": [[0]]}, "one step index per shunt bank"),
        ({"configurations": [[3, 0]]}, "out of range"),
        ({"configurations": [[0, -1]]}, "out of range"),
        ({"configurations": [[0.5, 0]]}, "integers"),
    ],
)
def test_listed_rejects_invalid_arguments(base_net, kwargs, match):
    with pytest.raises(ValueError, match=match):
        DiscreteShuntStepGenerator(base_net, SHUNTS, "listed", **kwargs)


def test_unknown_sampling_is_rejected(base_net):
    with pytest.raises(ValueError, match="Unknown shunt sampling"):
        DiscreteShuntStepGenerator(base_net, SHUNTS, "continuous")


def test_initializer_dispatch(base_net):
    assert isinstance(
        initialize_shunt_generator(None, base_net),
        NoShuntPerturbationGenerator,
    )
    assert isinstance(
        initialize_shunt_generator(NestedNamespace(type="none"), base_net),
        NoShuntPerturbationGenerator,
    )
    gen = initialize_shunt_generator(
        NestedNamespace(
            type="discrete_steps",
            sampling="uniform",
            n_shunt_variants=2,
            shunts=SHUNTS,
        ),
        base_net,
    )
    assert isinstance(gen, DiscreteShuntStepGenerator)
    assert len(list(gen.generate(_one(base_net)))) == 2


# --- configuration validation -------------------------------------------------


def _default_config() -> dict[str, Any]:
    with open("scripts/config/default.yaml") as stream:
        return yaml.safe_load(stream)


def _with_shunts(section: dict[str, Any]) -> dict[str, Any]:
    config = _default_config()
    config["shunt_perturbation"] = section
    return config


def test_config_without_section_dumps_unchanged():
    validated = validate_static_config(_default_config())
    assert "shunt_perturbation" not in validated


@pytest.mark.parametrize(
    "section",
    [
        {"type": "none"},
        {
            "type": "discrete_steps",
            "sampling": "uniform",
            "n_shunt_variants": 2,
            "shunts": SHUNTS,
        },
        {
            "type": "discrete_steps",
            "sampling": "listed",
            "configurations": [[0, 1], [2, 0]],
            "shunts": SHUNTS,
        },
    ],
    ids=["none", "uniform", "listed"],
)
def test_config_accepts_valid_sections(section):
    validated = validate_static_config(_with_shunts(copy.deepcopy(section)))
    assert validated["shunt_perturbation"]["type"] == section["type"]


@pytest.mark.parametrize(
    ("section", "match"),
    [
        (
            {"type": "discrete_steps", "sampling": "uniform", "shunts": SHUNTS},
            "n_shunt_variants",
        ),
        (
            {"type": "discrete_steps", "sampling": "listed", "shunts": SHUNTS},
            "configurations",
        ),
        (
            {
                "type": "discrete_steps",
                "sampling": "listed",
                "configurations": [[0]],
                "shunts": SHUNTS,
            },
            "one step index per shunt bank",
        ),
        (
            {
                "type": "discrete_steps",
                "sampling": "listed",
                "configurations": [[0, 2]],
                "shunts": SHUNTS,
            },
            "range",
        ),
        (
            {
                "type": "discrete_steps",
                "sampling": "uniform",
                "n_shunt_variants": 1,
                "shunts": [SHUNTS[0], SHUNTS[0]],
            },
            "listed only once",
        ),
        (
            {
                "type": "discrete_steps",
                "sampling": "continuous",
                "n_shunt_variants": 1,
                "shunts": SHUNTS,
            },
            "sampling",
        ),
        (
            {"type": "discrete_steps", "sampling": "uniform", "n_shunt_variants": 1},
            "shunts",
        ),
    ],
    ids=[
        "uniform-without-count",
        "listed-without-table",
        "listed-wrong-width",
        "listed-out-of-range",
        "duplicate-bus",
        "unknown-sampling",
        "missing-shunts",
    ],
)
def test_config_rejects_invalid_sections(section, match):
    with pytest.raises(ValueError, match=match):
        validate_static_config(_with_shunts(copy.deepcopy(section)))


def test_config_rejects_shunts_with_powsybl_pf():
    config = _with_shunts(
        {
            "type": "discrete_steps",
            "sampling": "uniform",
            "n_shunt_variants": 1,
            "shunts": SHUNTS,
        },
    )
    config["settings"]["mode"] = "pf"
    config["settings"]["pf_solver"] = "powsybl"
    config["network"]["reader"] = "powsybl"
    with pytest.raises(ValueError, match="powsybl"):
        validate_static_config(config)


# --- end-to-end generation ------------------------------------------------------


def _generation_config(data_dir: Path, mode: str, pf_solver: str) -> dict[str, Any]:
    return {
        "network": {
            "name": "ieee14",
            "source": "file",
            "network_dir": str(_GRID.parent),
        },
        "load": {
            "generator": "agg_load_profile",
            "agg_profile": "default",
            "scenarios": 2,
            "sigma": 0.2,
            "change_reactive_power": True,
            "global_range": 0.4,
            "max_scaling_factor": 4.0,
            "step_size": 0.05,
            "start_scaling_factor": 0.8,
        },
        "topology_perturbation": {"type": "none"},
        "generation_perturbation": {"type": "none"},
        "admittance_perturbation": {"type": "none"},
        "settings": {
            "num_processes": 1,
            "data_dir": str(data_dir),
            "large_chunk_size": 2,
            "overwrite": True,
            "mode": mode,
            "include_dc_res": False,
            "enable_solver_logs": False,
            "pf_fast": True,
            "dcpf_fast": True,
            "max_iter": 200,
            "pf_solver": pf_solver,
            "seed": 42,
        },
    }


def _bus_data(config: dict[str, Any]) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generate_power_flow_data(config)
    raw = Path(config["settings"]["data_dir"]) / "ieee14" / "raw"
    assert (raw / "error.log").read_text().count("Caught an exception") == 0
    return pd.read_parquet(raw / "bus_data.parquet")


@pytest.mark.parametrize(
    ("mode", "pf_solver"),
    [("pf", "powermodel"), ("pf", "lightsim2grid"), ("opf", "powermodel")],
)
def test_generation_writes_listed_shunt_steps(tmp_path, mode, pf_solver):
    if pf_solver == "lightsim2grid" and not l2g.is_lightsim2grid_available():
        pytest.skip("lightsim2grid is not installed")
    net = load_net_from_file(str(_GRID))
    row = net.bus_index_mapping[9]
    config = _generation_config(tmp_path, mode, pf_solver)
    config["shunt_perturbation"] = {
        "type": "discrete_steps",
        "sampling": "listed",
        "shunts": [{"bus": 9, "bs_steps_mvar": [0.0, 30.0]}],
        "configurations": [[0], [1]],
    }

    bus = _bus_data(config)
    at_shunt = bus[bus["bus"] == row].sort_values(["load_scenario_idx", "scenario"])

    # two load scenarios times two shunt configurations
    # bus_data stores GS/BS in per unit on baseMVA
    bs_pu = 30.0 / net.baseMVA
    assert bus["scenario"].nunique() == 4
    assert at_shunt.groupby("load_scenario_idx")["BS"].apply(list).tolist() == [
        [0.0, bs_pu],
        [0.0, bs_pu],
    ]
    # the switched-in capacitor raises the voltage of its bus
    vm = at_shunt.groupby("load_scenario_idx")["Vm"].apply(list).tolist()
    assert all(on > off for off, on in vm)


def test_generation_without_section_matches_none(tmp_path):
    """An absent section and ``type: none`` produce the same data."""
    absent = _generation_config(tmp_path / "absent", "pf", "powermodel")
    none = _generation_config(tmp_path / "none", "pf", "powermodel")
    none["shunt_perturbation"] = {"type": "none"}

    pd.testing.assert_frame_equal(_bus_data(absent), _bus_data(none))
