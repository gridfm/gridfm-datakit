"""Equivalence tests for the in-memory PowerModels data path.

The solvers avoid a MATPOWER file round-trip per solve by parsing the case
once in Julia (``_gfm_init_base``) and pushing only the mutable state per
solve (``_gfm_state``). These tests assert that the resulting data dict is
field-for-field equivalent to a fresh ``PowerModels.parse_file`` of the same
perturbed network, and that solver results agree.
"""

import copy
import os
import tempfile

import numpy as np
import pytest

from gridfm_datakit.network import load_net_from_file
from gridfm_datakit.process.process_network import (
    _solution_arrays,
    init_julia,
    pf_preprocessing,
)
from gridfm_datakit.process.solvers import (
    _julia_pm_data,
    run_opf,
    run_pf,
)
from gridfm_datakit.utils.idx_brch import BR_B, BR_R, BR_X, RATE_A
from gridfm_datakit.utils.idx_bus import BS, BUS_TYPE, GS, PD, PV, QD, REF, VA, VM
from gridfm_datakit.utils.idx_cost import COST
from gridfm_datakit.utils.idx_gen import GEN_BUS, PG, VG

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IEEE14_PATH = os.path.join(REPO_ROOT, "tests", "powsybl", "grids", "ieee14.m")
DUMMY_PATH = os.path.join(REPO_ROOT, "gridfm_datakit", "process", "dummy.m")


@pytest.fixture(scope="module")
def jl():
    return init_julia(max_iter=500, solver_log_dir=None)


@pytest.fixture()
def net():
    return load_net_from_file(IEEE14_PATH)


def perturb_richly(net, seed=0):
    """Apply every kind of mutation the pipeline can produce."""
    rng = np.random.default_rng(seed)
    n_bus = net.buses.shape[0]

    # load scenario: scale all loads, zero one previously loaded bus, and add
    # load to a bus that had none (stresses the synthetic zero-load components)
    net.Pd = net.Pd * rng.uniform(0.5, 1.5, n_bus)
    net.Qd = net.Qd * rng.uniform(0.5, 1.5, n_bus)
    loaded = np.where(net.buses[:, PD] != 0)[0]
    unloaded = np.where((net.buses[:, PD] == 0) & (net.buses[:, QD] == 0))[0]
    net.buses[loaded[0], [PD, QD]] = 0.0
    if len(unloaded) > 0:
        net.buses[unloaded[0], PD] = 12.5
        net.buses[unloaded[0], QD] = 3.1

    # OPF setpoints
    net.gens[:, PG] = rng.uniform(0, 50, net.gens.shape[0])
    net.gens[:, VG] = rng.uniform(0.98, 1.05, net.gens.shape[0])
    net.buses[:, VM] = rng.uniform(0.98, 1.05, n_bus)
    net.buses[:, VA] = rng.uniform(-10, 10, n_bus)

    # topology: drop a branch and a non-slack gen (handles PV->PQ demotion)
    net.deactivate_branches(np.array([net.idx_branches_in_service[3]]))
    droppable = [
        i for i in net.idx_gens_in_service if net.gens[i, 0] != net.ref_bus_idx
    ]
    net.deactivate_gens(np.array([droppable[0]]))

    # admittance + cost perturbations
    scale = rng.uniform(0.8, 1.2, net.branches.shape[0])
    net.branches[:, BR_R] = net.branches[:, BR_R] * scale
    net.branches[:, BR_X] = net.branches[:, BR_X] * scale
    net.branches[:, BR_B] = net.branches[:, BR_B] * scale
    net.gencosts[:, COST] = net.gencosts[:, COST] * rng.uniform(
        0.5,
        2.0,
        net.gencosts.shape[0],
    )
    return net


def parse_reference(net, jl):
    """Fresh parse_file of the perturbed net — the ground truth."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".m", delete=False) as f:
        path = f.name
    try:
        net.to_mpc(path)
        jl.seval(f'_ref_data = PowerModels.parse_file(raw"{path}")')
        return jl._ref_data
    finally:
        os.unlink(path)


COMPONENT_FIELDS = {
    "bus": ["bus_type", "vm", "va", "base_kv", "vmin", "vmax", "index"],
    "gen": [
        "pg",
        "qg",
        "vg",
        "gen_status",
        "gen_bus",
        "pmax",
        "pmin",
        "qmax",
        "qmin",
        "cost",
        "ncost",
    ],
    "branch": [
        "br_r",
        "br_x",
        "b_fr",
        "b_to",
        "br_status",
        "f_bus",
        "t_bus",
        "tap",
        "shift",
        "rate_a",
        "angmin",
        "angmax",
    ],
}


def test_state_matches_fresh_parse(net, jl):
    perturbed = perturb_richly(copy.deepcopy(net))

    data = _julia_pm_data(perturbed, jl)
    ref = parse_reference(perturbed, jl)

    for comp, fields in COMPONENT_FIELDS.items():
        assert set(data[comp].keys()) == set(ref[comp].keys()), comp
        for key in ref[comp]:
            for field in fields:
                got = np.asarray(data[comp][key][field], dtype=float)
                want = np.asarray(ref[comp][key][field], dtype=float)
                assert np.allclose(got, want, rtol=1e-12, atol=1e-12), (
                    f"{comp}[{key}].{field}: got {got}, want {want}"
                )

    # loads: compare per-bus aggregates; the in-memory path materializes a
    # zero-pd load for every bus, the reference only for loaded buses
    def loads_by_bus(d):
        out = {}
        for load in d["load"].values():
            bus = int(load["load_bus"])
            pd, qd = float(load["pd"]), float(load["qd"])
            acc = out.setdefault(bus, [0.0, 0.0])
            acc[0] += pd
            acc[1] += qd
        return out

    got_loads = loads_by_bus(data)
    want_loads = loads_by_bus(ref)
    for bus, (pd, qd) in got_loads.items():
        want_pd, want_qd = want_loads.get(bus, (0.0, 0.0))
        assert np.isclose(pd, want_pd, rtol=1e-12, atol=1e-15), f"pd bus {bus}"
        assert np.isclose(qd, want_qd, rtol=1e-12, atol=1e-15), f"qd bus {bus}"


def test_solver_results_match_file_path(net, jl):
    """Same solves via the data path and via a direct file solve must agree."""
    perturbed = perturb_richly(copy.deepcopy(net), seed=1)

    res_opf = run_opf(perturbed, jl)
    assert str(res_opf["termination_status"]) == "LOCALLY_SOLVED"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".m", delete=False) as f:
        path = f.name
    try:
        perturbed.to_mpc(path)
        ref_opf = jl.run_opf(path)
    finally:
        os.unlink(path)

    assert np.isclose(
        res_opf["objective"],
        ref_opf["objective"],
        rtol=1e-8,
    )
    for k in res_opf["solution"]["bus"]:
        assert np.isclose(
            res_opf["solution"]["bus"][k]["vm"],
            ref_opf["solution"]["bus"][k]["vm"],
            rtol=1e-8,
            atol=1e-10,
        )


def _shunts_by_bus(d):
    """Per-bus (gs, bs) sums over the in-service shunts of a data dict."""
    out = {}
    for shunt in d.get("shunt", {}).values():
        if int(shunt["status"]) == 0:
            continue
        acc = out.setdefault(int(shunt["shunt_bus"]), [0.0, 0.0])
        acc[0] += float(shunt["gs"])
        acc[1] += float(shunt["bs"])
    return out


def _assert_shunts_match(data, ref):
    got, want = _shunts_by_bus(data), _shunts_by_bus(ref)
    for bus in set(got) | set(want):
        g = got.get(bus, (0.0, 0.0))
        w = want.get(bus, (0.0, 0.0))
        assert np.allclose(g, w, rtol=1e-12, atol=1e-15), f"shunt bus {bus}: {g} vs {w}"


def test_shunt_values_match_fresh_parse(net, jl):
    """GS/BS of the bus table reach PowerModels, including buses without a base shunt."""
    shunted = np.where((net.buses[:, BS] != 0) | (net.buses[:, GS] != 0))[0]
    plain = np.where((net.buses[:, BS] == 0) & (net.buses[:, GS] == 0))[0]
    assert len(shunted) > 0 and len(plain) > 0

    mutated = copy.deepcopy(net)
    mutated.buses[shunted[0], BS] = 7.5
    mutated.buses[plain[0], BS] = -4.0
    mutated.buses[plain[0], GS] = 0.3
    _assert_shunts_match(_julia_pm_data(mutated, jl), parse_reference(mutated, jl))

    # switching the new shunt back off must not leave a stale value behind
    restored = copy.deepcopy(net)
    _assert_shunts_match(_julia_pm_data(restored, jl), parse_reference(restored, jl))


def test_shunt_change_moves_solver_results_like_file_path(net, jl):
    mutated = copy.deepcopy(net)
    plain = np.where((net.buses[:, BS] == 0) & (net.buses[:, GS] == 0))[0]
    mutated.buses[plain[-1], BS] = 25.0

    res = run_opf(mutated, jl)
    base = run_opf(net, jl)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".m", delete=False) as f:
        path = f.name
    try:
        mutated.to_mpc(path)
        ref = jl.run_opf(path)
    finally:
        os.unlink(path)

    assert np.isclose(res["objective"], ref["objective"], rtol=1e-8)
    assert not np.isclose(res["objective"], base["objective"], rtol=1e-10)


def test_branch_limit_change_forces_reparse(net, jl):
    """RATE_A changed after a cached solve must not leave PowerModels with the
    stale limit (regression: only R/X/B/status were pushed per solve, so a
    same-fingerprint reuse silently kept old ratings/tap/shift/angle limits)."""
    mutated = copy.deepcopy(net)
    _julia_pm_data(mutated, jl)  # warm the cache at the original rate_a

    mutated.branches[:, RATE_A] = mutated.branches[:, RATE_A] * 0.5
    data = _julia_pm_data(mutated, jl)
    ref = parse_reference(mutated, jl)

    for key in ref["branch"]:
        assert np.isclose(
            data["branch"][key]["rate_a"],
            ref["branch"][key]["rate_a"],
        ), f"branch[{key}].rate_a stale after RATE_A mutation"


def test_base_reinit_on_network_switch(jl):
    """Feeding a different base network must re-initialize the Julia base."""
    net_a = load_net_from_file(IEEE14_PATH)
    net_b = load_net_from_file(DUMMY_PATH)

    res_a = run_opf(net_a, jl)
    res_b = run_opf(net_b, jl)
    assert len(res_a["solution"]["bus"]) == 14
    assert len(res_b["solution"]["bus"]) == 5
    # and back
    res_a2 = run_opf(net_a, jl)
    assert len(res_a2["solution"]["bus"]) == 14


def test_state_buffer_is_reused_and_fully_reset(net, jl):
    """A PF-mutated Julia buffer must be reset before the next scenario.

    The performance contract is one work dictionary per active base case, not
    one deep copy per solve.  Reuse is safe only if every scenario-controlled
    field is restored after PowerModels mutates the previous PF input.
    """
    opf_result = run_opf(net, jl)
    pf_net = pf_preprocessing(copy.deepcopy(net), opf_result)
    target = perturb_richly(copy.deepcopy(net), seed=7)
    reference = parse_reference(target, jl)
    for function_name in (
        "run_pf_fast_data",
        "run_pf_data",
        "run_dcpf_fast_data",
        "run_dcpf_data",
    ):
        first = _julia_pm_data(pf_net, jl)
        first_id = int(jl.objectid(first))
        result = getattr(jl, function_name)(first)
        assert str(result["termination_status"]) in ("True", "LOCALLY_SOLVED")

        reused = _julia_pm_data(target, jl)
        assert int(jl.objectid(reused)) == first_id
        for component, fields in COMPONENT_FIELDS.items():
            for key in reference[component]:
                assert set(reused[component][key].keys()) == set(
                    reference[component][key].keys(),
                ), f"extra stale fields after {function_name}"
                for field in fields:
                    got = np.asarray(reused[component][key][field], dtype=float)
                    want = np.asarray(reference[component][key][field], dtype=float)
                    assert np.allclose(got, want, rtol=1e-12, atol=1e-12), (
                        f"stale {component}[{key}].{field} after {function_name}: "
                        f"got {got}, want {want}"
                    )


def test_pf_preprocessing_keeps_complete_opf_operating_point(net, jl):
    """PF starts need P/Q dispatch and voltage magnitude/angle, with units fixed."""
    result = run_opf(net, jl)
    prepared = pf_preprocessing(copy.deepcopy(net), result)
    _, gen_pq, bus_vmva = _solution_arrays(result, prepared)

    np.testing.assert_allclose(
        prepared.Pg_gen[prepared.idx_gens_in_service],
        gen_pq[:, 0] * prepared.baseMVA,
    )
    np.testing.assert_allclose(
        prepared.Qg_gen[prepared.idx_gens_in_service],
        gen_pq[:, 1] * prepared.baseMVA,
    )
    np.testing.assert_allclose(prepared.Vm, bus_vmva[:, 0])
    np.testing.assert_allclose(prepared.Va, np.rad2deg(bus_vmva[:, 1]))
    for gen_idx in prepared.idx_gens_in_service:
        bus_idx = int(prepared.gens[gen_idx, GEN_BUS])
        np.testing.assert_allclose(
            prepared.gens[gen_idx, VG],
            prepared.Vm[bus_idx],
        )


def _prepare_without_vg_sync(net, res):
    """Historical pf_preprocessing: copy pg/qg/vm/va, leave gen.vg untouched."""
    _, gen_pq, bus_vmva = _solution_arrays(res, net)
    net.Pg_gen = gen_pq[:, 0] * net.baseMVA
    net.Qg_gen = gen_pq[:, 1] * net.baseMVA
    net.Vm = bus_vmva[:, 0]
    net.Va = np.rad2deg(bus_vmva[:, 1])
    return net


@pytest.mark.parametrize("fast", [True, False])
def test_pf_matches_opf_setpoints_with_or_without_vg_sync(net, jl, fast):
    """PF holds OPF PV/REF voltages; syncing gen.vg must not change the PF.

    PowerModels seeds PV/REF vm from bus.vm, not gen.vg. Force a large vg
    mismatch on the unsynced copy so a regression that started controlling
    to vg would fail this comparison.
    """
    opf = run_opf(net, jl)
    assert str(opf["termination_status"]) == "LOCALLY_SOLVED"
    _, _, opf_vmva = _solution_arrays(opf, net)
    opf_vm = opf_vmva[:, 0]

    synced = pf_preprocessing(copy.deepcopy(net), opf)
    stale = _prepare_without_vg_sync(copy.deepcopy(net), opf)
    stale.gens[stale.idx_gens_in_service, VG] = 0.9

    assert not np.allclose(
        synced.gens[synced.idx_gens_in_service, VG],
        stale.gens[stale.idx_gens_in_service, VG],
    ), "test is vacuous unless gen.vg differs between the two nets"

    pf_synced = run_pf(synced, jl, fast=fast)
    pf_stale = run_pf(stale, jl, fast=fast)
    _, _, vmva_synced = _solution_arrays(pf_synced, synced)
    _, _, vmva_stale = _solution_arrays(pf_stale, stale)

    np.testing.assert_allclose(
        vmva_synced[:, 0],
        vmva_stale[:, 0],
        rtol=1e-8,
        atol=1e-6,
        err_msg="PF bus.vm changed when gen.vg was left unsynced",
    )
    np.testing.assert_allclose(
        vmva_synced[:, 1],
        vmva_stale[:, 1],
        rtol=1e-8,
        atol=1e-6,
        err_msg="PF bus.va changed when gen.vg was left unsynced",
    )

    pv_ref = (net.buses[:, BUS_TYPE] == PV) | (net.buses[:, BUS_TYPE] == REF)
    np.testing.assert_allclose(
        vmva_synced[pv_ref, 0],
        opf_vm[pv_ref],
        rtol=1e-8,
        atol=1e-6,
        err_msg="PF did not hold OPF voltage on PV/REF buses",
    )


def test_rectangular_opf_matches_polar_objective_and_cleans_starts(net, jl):
    """The opt-in ACR path must return standard vm/va output and no stale starts."""
    polar = run_opf(net, jl)
    jl.seval('global _GFM_OPF_FORMULATION = "rectangular"')
    try:
        rectangular = run_opf(net, jl)
    finally:
        jl.seval('global _GFM_OPF_FORMULATION = "polar"')
    data = _julia_pm_data(net, jl)

    assert str(rectangular["termination_status"]) == "LOCALLY_SOLVED"
    assert np.isclose(
        float(rectangular["objective"]),
        float(polar["objective"]),
        rtol=1e-7,
    )
    for bus in data["bus"].values():
        assert "vr_start" not in bus and "vi_start" not in bus
    for gen in data["gen"].values():
        assert "pg_start" not in gen and "qg_start" not in gen
