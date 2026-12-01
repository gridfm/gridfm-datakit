"""Tests for generator reactive limits in PF mode (``settings.enforce_q_limits``)."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridfm_datakit import generate_power_flow_data
from gridfm_datakit import lightsim2grid as l2g
from gridfm_datakit import powsybl
from gridfm_datakit.config import validate_static_config
from gridfm_datakit.network import load_net_from_file
from gridfm_datakit.process.process_network import _solution_arrays, pf_post_processing
from gridfm_datakit.process.q_limits import (
    Q_LIMIT_TOL_MVAR,
    settle_native_q_limits,
    solve_with_q_limits,
)
from gridfm_datakit.utils.column_names import BUS_COLUMNS, GEN_COLUMNS
from gridfm_datakit.utils.idx_bus import BUS_TYPE, PD, PQ, QD, REF
from gridfm_datakit.utils.idx_gen import GEN_BUS, PG, QMAX, QMIN, VG
from gridfm_datakit.validation import validate_generated_data


def _q_limits_available() -> bool:
    try:
        l2g.check_q_limits_available()
    except ImportError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _q_limits_available(),
    reason="needs lightsim2grid >= 1.3. Install with: pip install gridfm-datakit[lightsim2grid]",
)

_GRID = Path(__file__).parents[1] / "powsybl" / "grids" / "ieee14.m"

needs_powsybl = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[powsybl]",
)


def _stressed(split_bus: bool = False):
    """ieee14 with enough extra load that several PV buses hit a reactive limit.

    With ``split_bus`` the generator of bus 1 is split in two units with
    different limits, so the bus total, not each unit, decides the switch.
    """
    net = load_net_from_file(str(_GRID))
    net.buses[:, PD] *= 1.3
    net.buses[:, QD] *= 1.6
    if split_bus:
        twin = net.gens[1].copy()
        net.gens[1, [QMIN, QMAX]] = -15, 10
        twin[[QMIN, QMAX]] = -15, 20
        net.gens[1, PG] *= 0.5
        twin[PG] *= 0.5
        net.gens = np.vstack([net.gens, twin])
        net.gencosts = np.vstack([net.gencosts, net.gencosts[1]])
    return net


def _native(net):
    conv = l2g.to_lightsim2grid(net, enforce_q_limits=True)
    res = l2g.run_ls_pf(conv.ls_net, net, conv.mapping_l2g, as_arrays=True)
    settle_native_q_limits(net, res)
    return res


def _loop(net):
    def solve(work):
        conv = l2g.to_lightsim2grid(work)
        res = l2g.run_ls_pf(conv.ls_net, work, conv.mapping_l2g, as_arrays=True)
        return (*_solution_arrays(res, work), res["solve_time"])

    return solve_with_q_limits(net, solve)


def _powsybl(net, enforce_q_limits=True):
    conv = powsybl.to_powsybl(net)
    if enforce_q_limits:
        powsybl.free_slack_reactive_limits(conv.pp_net, net, conv.mapping_p2g)
    meta = powsybl.pypowsybl.loadflow.run_ac(
        conv.pp_net,
        powsybl.get_default_lf_params(enforce_q_limits),
    )
    res = powsybl.get_pf_res(conv.pp_net, 0.0, meta, conv.mapping_p2g)
    res["solution"]["arrays"] = _solution_arrays(res, net)
    if enforce_q_limits:
        settle_native_q_limits(net, res)
    return res


@needs_powsybl
@pytest.mark.parametrize("split_bus", [False, True])
def test_powsybl_and_generic_loop_agree(split_bus):
    """Open Load Flow's reactive limits give the point of the generic loop."""
    net = _stressed(split_bus)
    pp_res, loop = _powsybl(net), _loop(net)
    _, gen_pp, v_pp = pp_res["solution"]["arrays"]
    _, gen_loop, v_loop = loop["solution"]["arrays"]
    np.testing.assert_array_equal(
        pp_res["solution"]["q_limited"],
        loop["solution"]["q_limited"],
    )
    # Open Load Flow stops at a looser mismatch than lightsim2grid
    np.testing.assert_allclose(v_pp, v_loop, atol=1e-4)
    np.testing.assert_allclose(gen_pp, gen_loop, atol=1e-3)


@needs_powsybl
def test_powsybl_ignores_limits_when_off():
    """Flag off: Open Load Flow holds the voltages, like the other solvers."""
    net = _stressed()
    pp_res = _powsybl(net, enforce_q_limits=False)
    conv = l2g.to_lightsim2grid(net)
    ls_res = l2g.run_ls_pf(conv.ls_net, net, conv.mapping_l2g, as_arrays=True)
    _, gen_pp, v_pp = pp_res["solution"]["arrays"]
    _, gen_ls, v_ls = ls_res["solution"]["arrays"]
    np.testing.assert_allclose(v_pp, v_ls, atol=1e-4)
    np.testing.assert_allclose(gen_pp[:, 1], gen_ls[:, 1], atol=1e-3)
    assert np.any(gen_pp[1:, 1] * net.baseMVA > net.gens[1:, QMAX] + 1)


@pytest.mark.parametrize("split_bus", [False, True])
def test_native_and_generic_loop_agree(split_bus):
    """lightsim2grid's own outer loop and the solver-agnostic loop give the same point."""
    net = _stressed(split_bus)
    native, loop = _native(net), _loop(net)
    _, gen_native, v_native = native["solution"]["arrays"]
    _, gen_loop, v_loop = loop["solution"]["arrays"]
    np.testing.assert_allclose(v_native, v_loop, atol=1e-8)
    np.testing.assert_allclose(gen_native, gen_loop, atol=1e-7)
    np.testing.assert_array_equal(
        native["solution"]["q_limited"],
        loop["solution"]["q_limited"],
    )
    assert np.count_nonzero(loop["solution"]["q_limited"]) >= 2


@pytest.mark.parametrize("split_bus", [False, True])
def test_limits_hold_and_columns_are_filled(split_bus):
    net = _stressed(split_bus)
    data = pf_post_processing(0, net, _loop(net), None, include_dc_res=False)
    gen = pd.DataFrame(data["gen"], columns=GEN_COLUMNS)
    bus = pd.DataFrame(data["bus"], columns=BUS_COLUMNS)

    limited = gen["q_limited"].to_numpy()
    q = gen["q_mvar"].to_numpy()
    not_slack = gen["is_slack_gen"].to_numpy() == 0
    assert np.all(q[not_slack] <= net.gens[not_slack, QMAX] + Q_LIMIT_TOL_MVAR)
    assert np.all(q[not_slack] >= net.gens[not_slack, QMIN] - Q_LIMIT_TOL_MVAR)
    np.testing.assert_allclose(q[limited > 0], net.gens[limited > 0, QMAX])
    np.testing.assert_allclose(q[limited < 0], net.gens[limited < 0, QMIN])

    # the switched buses are PQ, the others keep their type and voltage set point
    switched = np.unique(net.gens[limited != 0, GEN_BUS].astype(int))
    final = bus["bus_type_final"].to_numpy()
    assert np.all(final[switched] == PQ)
    kept = np.setdiff1d(np.arange(len(final)), switched)
    np.testing.assert_array_equal(final[kept], net.buses[kept, BUS_TYPE])
    regulated = limited == 0
    np.testing.assert_allclose(
        bus["Vm"].to_numpy()[net.gens[regulated, GEN_BUS].astype(int)],
        gen["vg_setpoint"].to_numpy()[regulated],
        atol=1e-8,
    )
    # the one-hot keeps the nominal type
    assert bus.loc[switched, "PV"].eq(1).all()


def test_without_limits_nothing_changes():
    """Flag off: same solution as before, nothing flagged, set points recorded."""
    net = _stressed()
    conv = l2g.to_lightsim2grid(net)
    res = l2g.run_ls_pf(conv.ls_net, net, conv.mapping_l2g, as_arrays=True)
    data = pf_post_processing(0, net, res, None, include_dc_res=False)
    gen = pd.DataFrame(data["gen"], columns=GEN_COLUMNS)
    bus = pd.DataFrame(data["bus"], columns=BUS_COLUMNS)
    assert gen["q_limited"].eq(0).all()
    np.testing.assert_array_equal(bus["bus_type_final"], net.buses[:, BUS_TYPE])
    np.testing.assert_array_equal(gen["vg_setpoint"], net.gens[:, VG])
    # and the unlimited solution does break the limits, so the tests above mean something
    assert np.any(gen["q_mvar"].to_numpy()[1:] > net.gens[1:, QMAX] + 1)


def test_slack_is_never_limited():
    net = _stressed()
    slack = net.buses[net.gens[:, GEN_BUS].astype(int), BUS_TYPE] == REF
    results = [_native(net), _loop(net)]
    if powsybl.is_powsybl_available():
        results.append(_powsybl(net))
    for res in results:
        assert np.all(res["solution"]["q_limited"][slack] == 0)


def _config(tmp_path, **settings):
    return {
        "network": {
            "name": "ieee14",
            "source": "file",
            "network_dir": str(_GRID.parent),
        },
        "load": {
            "generator": "agg_load_profile",
            "agg_profile": "default",
            "scenarios": 4,
            "sigma": 0.2,
            "change_reactive_power": True,
            "global_range": 0.4,
            "max_scaling_factor": 4.0,
            "step_size": 0.05,
            "start_scaling_factor": 1.2,
        },
        # every single outage: the OPF set points no longer fit, and some PV
        # buses need more reactive power than their generators have
        "topology_perturbation": {
            "type": "n_minus_k",
            "k": 1,
            "elements": ["branch", "gen"],
        },
        "generation_perturbation": {"type": "none"},
        "admittance_perturbation": {"type": "none"},
        "settings": {
            "num_processes": 1,
            "large_chunk_size": 4,
            "overwrite": True,
            "mode": "pf",
            "include_dc_res": True,
            "enable_solver_logs": False,
            "pf_fast": True,
            "dcpf_fast": True,
            "max_iter": 200,
            "pf_solver": "lightsim2grid",
            "seed": 42,
            "data_dir": str(tmp_path),
            **settings,
        },
    }


def test_config_rejects_limits_in_opf_mode(tmp_path):
    config = _config(tmp_path, enforce_q_limits=True, mode="opf")
    with pytest.raises(ValueError, match="mode: pf only"):
        validate_static_config(config)


def test_config_default_is_off(tmp_path):
    assert (
        validate_static_config(_config(tmp_path))["settings"]["enforce_q_limits"]
        is False
    )


def _generate(tmp_path, pf_solver):
    out = tmp_path / pf_solver
    config = _config(out, enforce_q_limits=True, pf_solver=pf_solver)
    if pf_solver == "powsybl":
        config["network"]["reader"] = "powsybl"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        file_paths = generate_power_flow_data(config)
    # the whole validation suite, Q-limited generators included
    validate_generated_data(file_paths, "pf", 100.0)
    raw = out / "ieee14" / "raw"
    # with the limits some outages have no solution; they are logged and skipped
    failures = (raw / "error.log").read_text().count("Caught an exception")
    return (
        failures,
        pd.read_parquet(raw / "bus_data.parquet"),
        pd.read_parquet(raw / "gen_data.parquet"),
    )


def test_generate_with_limits_matches_across_solvers(tmp_path):
    """PowerModels (generic loop) and lightsim2grid (native loop) give the same data."""
    failures_ls, bus_ls, gen_ls = _generate(tmp_path, "lightsim2grid")
    failures_pm, bus_pm, gen_pm = _generate(tmp_path, "powermodel")
    assert failures_ls == failures_pm
    assert gen_ls["q_limited"].ne(0).any()
    pd.testing.assert_series_equal(gen_ls["q_limited"], gen_pm["q_limited"])
    pd.testing.assert_series_equal(bus_ls["bus_type_final"], bus_pm["bus_type_final"])
    np.testing.assert_allclose(bus_ls["Vm"], bus_pm["Vm"], atol=1e-6)
    np.testing.assert_allclose(gen_ls["q_mvar"], gen_pm["q_mvar"], atol=1e-3)


@needs_powsybl
def test_generate_with_limits_on_powsybl(tmp_path):
    """The powsybl path writes Q-limited data that passes the validation."""
    _, bus, gen = _generate(tmp_path, "powsybl")
    limited = gen["q_limited"].ne(0)
    assert limited.any()
    assert gen.loc[limited, "is_slack_gen"].eq(0).all()
    assert bus["bus_type_final"].eq(PQ).sum() > bus["PQ"].eq(1).sum()
