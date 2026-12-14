"""Tests for the discrete shunt step perturbation and its configuration."""

import copy
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

import gridfm_datakit.process.process_network as process_network
from gridfm_datakit import (
    generate_power_flow_data,
    generate_power_flow_data_distributed,
)
from gridfm_datakit.config import validate_static_config
from gridfm_datakit.network import load_net_from_file
from gridfm_datakit.perturbations.admittance_perturbation import (
    NoAdmittancePerturbationGenerator,
)
from gridfm_datakit.perturbations.generator_perturbation import (
    NoGenPerturbationGenerator,
)
from gridfm_datakit.perturbations.shunt_perturbation import (
    DiscreteShuntStepGenerator,
    NoShuntPerturbationGenerator,
)
from gridfm_datakit.perturbations.topology_perturbation import NoPerturbationGenerator
from gridfm_datakit.utils.idx_bus import BS, GS
from gridfm_datakit.utils.param_handler import (
    NestedNamespace,
    initialize_shunt_generator,
)
from gridfm_datakit.utils.power_balance import compute_bus_balance

_GRID = Path(__file__).parent / "powsybl" / "grids" / "ieee14.m"


@pytest.fixture(scope="module")
def base_net():
    return load_net_from_file(str(_GRID))


def _one(net):
    yield net


def _copies(net, n):
    for _ in range(n):
        yield copy.deepcopy(net)


SHUNTS = [
    {"bus": 9, "bs_steps_mvar": [0.0, 10.0, 19.0]},
    {"bus": 5, "bs_steps_mvar": [-5.0, 0.0], "gs_steps_mw": [0.5, 0.0]},
]


def test_no_perturbation_yields_input_unchanged(base_net):
    net = copy.deepcopy(base_net)
    out = list(NoShuntPerturbationGenerator().generate(_one(net)))
    assert len(out) == 1
    assert out[0] is net


def test_listed_draws_one_allowed_row_per_example(base_net):
    gen = DiscreteShuntStepGenerator(
        base_net,
        SHUNTS,
        "listed",
        configurations=[[0, 0], [2, 1], [1, 0]],
    )
    original = base_net.buses.copy()
    np.random.seed(0)
    out = list(gen.generate(_copies(base_net, 30)))

    # one example out per example in, never more
    assert len(out) == 30
    row9 = base_net.bus_index_mapping[9]
    row5 = base_net.bus_index_mapping[5]
    drawn = {(n.buses[row9, BS], n.buses[row5, BS], n.buses[row5, GS]) for n in out}
    allowed = {(0.0, -5.0, 0.5), (19.0, 0.0, 0.0), (10.0, -5.0, 0.5)}
    assert drawn <= allowed
    assert len(drawn) > 1
    # GS of a bank without gs_steps_mw is left as it was
    assert all(n.buses[row9, GS] == original[row9, GS] for n in out)
    # the input network is not modified and the other buses are untouched
    np.testing.assert_array_equal(base_net.buses, original)
    other = np.ones(original.shape[0], dtype=bool)
    other[[row9, row5]] = False
    for n in out:
        np.testing.assert_array_equal(n.buses[other], original[other])


def test_uniform_draws_one_step_per_bank(base_net):
    gen = DiscreteShuntStepGenerator(base_net, SHUNTS, "uniform")
    row9 = base_net.bus_index_mapping[9]
    row5 = base_net.bus_index_mapping[5]

    np.random.seed(3)
    out = list(gen.generate(_copies(base_net, 30)))

    assert len(out) == 30
    bs9 = [n.buses[row9, BS] for n in out]
    assert set(bs9) == {0.0, 10.0, 19.0}
    # BS and GS of a bank always come from the same step
    assert {(n.buses[row5, BS], n.buses[row5, GS]) for n in out} == {
        (-5.0, 0.5),
        (0.0, 0.0),
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sampling": "uniform"},
        {"sampling": "listed", "configurations": [[0, 0], [2, 1]]},
    ],
    ids=["uniform", "listed"],
)
def test_draws_follow_the_seed(base_net, kwargs):
    gen = DiscreteShuntStepGenerator(base_net, SHUNTS, **kwargs)
    row9 = base_net.bus_index_mapping[9]

    np.random.seed(3)
    first = [n.buses[row9, BS] for n in gen.generate(_copies(base_net, 20))]
    np.random.seed(3)
    second = [n.buses[row9, BS] for n in gen.generate(_copies(base_net, 20))]

    assert first == second


@pytest.mark.parametrize(
    ("shunts", "kwargs", "match"),
    [
        ([], {}, "at least one shunt bank"),
        ([{"bus": 999, "bs_steps_mvar": [0.0]}], {}, "not a bus"),
        (
            [{"bus": 9, "bs_steps_mvar": [0.0]}, {"bus": 9, "bs_steps_mvar": [1.0]}],
            {},
            "more than once",
        ),
        ([{"bus": 9, "bs_steps_mvar": []}], {}, "non-empty"),
        (
            [{"bus": 9, "bs_steps_mvar": [0.0, 1.0], "gs_steps_mw": [0.0]}],
            {},
            "as many steps",
        ),
        (SHUNTS, {"configurations": [[0, 0]]}, "only used with listed"),
    ],
)
def test_uniform_rejects_invalid_arguments(base_net, shunts, kwargs, match):
    with pytest.raises(ValueError, match=match):
        DiscreteShuntStepGenerator(base_net, shunts, "uniform", **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "non-empty configurations"),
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
            shunts=SHUNTS,
        ),
        base_net,
    )
    assert isinstance(gen, DiscreteShuntStepGenerator)
    assert len(list(gen.generate(_copies(base_net, 2)))) == 2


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
            {
                "type": "discrete_steps",
                "sampling": "uniform",
                "n_shunt_variants": 2,
                "shunts": SHUNTS,
            },
            "n_shunt_variants",
        ),
        (
            {
                "type": "discrete_steps",
                "sampling": "uniform",
                "configurations": [[0, 1]],
                "shunts": SHUNTS,
            },
            "only used with listed",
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
                "shunts": [SHUNTS[0], SHUNTS[0]],
            },
            "listed only once",
        ),
        (
            {
                "type": "discrete_steps",
                "sampling": "continuous",
                "shunts": SHUNTS,
            },
            "sampling",
        ),
        (
            {"type": "discrete_steps", "sampling": "uniform"},
            "shunts",
        ),
    ],
    ids=[
        "removed-variant-count",
        "uniform-with-table",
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
            "shunts": SHUNTS,
        },
    )
    config["settings"]["mode"] = "pf"
    config["settings"]["pf_solver"] = "powsybl"
    config["network"]["reader"] = "powsybl"
    with pytest.raises(ValueError, match="powsybl"):
        validate_static_config(config)


# --- position in the PF pipeline -------------------------------------------------


def test_pf_mode_runs_the_opf_with_the_base_shunts(base_net, monkeypatch, tmp_path):
    """In PF mode the banks are switched after the OPF, like the topology."""
    row = base_net.bus_index_mapping[9]
    base_bs = base_net.buses[row, BS]
    seen = []

    def fake_opf(net, jl):
        seen.append(net.buses[row, BS])
        raise RuntimeError("stop after the OPF")

    monkeypatch.setattr(process_network, "run_opf", fake_opf)
    scenarios = np.stack([base_net.Pd, base_net.Qd], axis=-1)[:, None, :]
    process_network.process_scenario_pf_mode(
        base_net,
        scenarios,
        0,
        NoPerturbationGenerator(),
        NoGenPerturbationGenerator(),
        NoAdmittancePerturbationGenerator(),
        [],
        str(tmp_path / "error.log"),
        False,
        True,
        True,
        None,
        shunt_generator=DiscreteShuntStepGenerator(
            base_net,
            [{"bus": 9, "bs_steps_mvar": [30.0]}],
            "uniform",
        ),
    )

    assert base_bs != 30.0
    assert seen == [base_bs]


# --- end-to-end generation ------------------------------------------------------


def _generation_config(
    data_dir: Path,
    mode: str,
    pf_solver: str,
    scenarios: int = 6,
) -> dict[str, Any]:
    return {
        "network": {
            "name": "ieee14",
            "source": "file",
            "network_dir": str(_GRID.parent),
        },
        "load": {
            "generator": "agg_load_profile",
            "agg_profile": "default",
            "scenarios": scenarios,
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
            "large_chunk_size": scenarios,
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


# one bank at bus 9, switched between off and a 30 MVAr capacitor
_BANK_SECTION = {
    "type": "discrete_steps",
    "sampling": "listed",
    "shunts": [{"bus": 9, "bs_steps_mvar": [0.0, 30.0]}],
    "configurations": [[0], [1]],
}


def _generate(
    config: dict[str, Any],
    distributed: bool = False,
    allow_errors: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the generation and return its bus and branch data."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if distributed:
            generate_power_flow_data_distributed(config)
        else:
            generate_power_flow_data(config)
    raw = Path(config["settings"]["data_dir"]) / "ieee14" / "raw"
    if not allow_errors:
        assert (raw / "error.log").read_text().count("Caught an exception") == 0
    return (
        pd.read_parquet(raw / "bus_data.parquet"),
        pd.read_parquet(raw / "branch_data.parquet"),
    )


def _bus_data(config: dict[str, Any]) -> pd.DataFrame:
    return _generate(config)[0]


def _q_mismatch(bus: pd.DataFrame, branch: pd.DataFrame, row: int, base_mva: float):
    """Reactive power mismatch (MVAr) of every sample at one bus."""
    balance = compute_bus_balance(
        bus,
        branch,
        branch[["pf", "qf", "pt", "qt"]],
        False,
        sn_mva=base_mva,
    )
    return balance.loc[balance["bus"] == row].sort_values("scenario")["Q_mis_ac"]


def _assert_solved_with_the_written_steps(bus, branch, row, base_mva):
    """The solved state balances with the written BS and not without it."""
    on = bus.loc[bus["bus"] == row].sort_values("scenario")["BS"].to_numpy() > 0
    assert np.all(_q_mismatch(bus, branch, row, base_mva).to_numpy() < 1.0)
    ignored = bus.copy()
    ignored["BS"] = 0.0
    assert np.all(_q_mismatch(ignored, branch, row, base_mva).to_numpy()[on] > 10.0)


@pytest.mark.parametrize("mode", ["pf", "opf"])
def test_generation_draws_one_listed_row_per_scenario(tmp_path, mode):
    net = load_net_from_file(str(_GRID))
    row = net.bus_index_mapping[9]
    config = _generation_config(tmp_path, mode, "powermodel")
    config["shunt_perturbation"] = copy.deepcopy(_BANK_SECTION)

    bus, branch = _generate(config)

    # one sample per load scenario, never more
    assert bus["scenario"].nunique() == config["load"]["scenarios"]
    # bus_data stores GS/BS in per unit on baseMVA; both rows get drawn
    at_shunt = bus[bus["bus"] == row]
    assert set(at_shunt["BS"]) == {0.0, 30.0 / net.baseMVA}
    _assert_solved_with_the_written_steps(bus, branch, row, net.baseMVA)


def test_pf_topology_variants_draw_their_own_steps(tmp_path):
    """The banks are switched after the OPF, with one draw per topology variant."""
    net = load_net_from_file(str(_GRID))
    row = net.bus_index_mapping[9]
    config = _generation_config(tmp_path, "pf", "powermodel", scenarios=4)
    config["topology_perturbation"] = {"type": "n_minus_k", "k": 1, "elements": ["gen"]}
    config["shunt_perturbation"] = copy.deepcopy(_BANK_SECTION)

    bus, _ = _generate(config, allow_errors=True)
    at_shunt = bus[bus["bus"] == row]

    per_load = at_shunt.groupby("load_scenario_idx")
    assert per_load["scenario"].nunique().max() > 1
    # variants of one load scenario do not all share the same draw
    assert per_load["BS"].nunique().max() > 1


def test_distributed_generation_draws_shunt_steps(tmp_path):
    net = load_net_from_file(str(_GRID))
    row = net.bus_index_mapping[9]
    config = _generation_config(tmp_path, "pf", "powermodel", scenarios=4)
    config["settings"]["num_processes"] = 2
    config["settings"]["large_chunk_size"] = 2
    config["shunt_perturbation"] = {
        "type": "discrete_steps",
        "sampling": "uniform",
        "shunts": [{"bus": 9, "bs_steps_mvar": [0.0, 30.0]}],
    }

    bus, branch = _generate(config, distributed=True)

    assert bus["scenario"].nunique() == config["load"]["scenarios"]
    assert set(bus.loc[bus["bus"] == row, "BS"]) <= {0.0, 30.0 / net.baseMVA}
    _assert_solved_with_the_written_steps(bus, branch, row, net.baseMVA)


def test_generation_without_section_matches_none(tmp_path):
    """An absent section and ``type: none`` produce the same data."""
    absent = _generation_config(tmp_path / "absent", "pf", "powermodel", scenarios=2)
    none = _generation_config(tmp_path / "none", "pf", "powermodel", scenarios=2)
    none["shunt_perturbation"] = {"type": "none"}

    pd.testing.assert_frame_equal(_bus_data(absent), _bus_data(none))
