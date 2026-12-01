"""
Generator reactive power limits in PF mode.

A plain AC power flow holds every PV bus at its voltage set point, whatever
reactive power that takes. With ``settings.enforce_q_limits`` a PV bus whose
generators would leave their summed ``[QMIN, QMAX]`` range is switched to PQ,
with its generators fixed at that limit, and the power flow is solved again.
A switched bus is never switched back. The slack bus is never limited.

lightsim2grid and PowSyBl (Open Load Flow) do this natively (see
:func:`gridfm_datakit.lightsim2grid.convert.to_lightsim2grid` and
:func:`gridfm_datakit.powsybl.get_default_lf_params`);
:func:`solve_with_q_limits` does it around any other power flow solver.

Limits are checked per bus: all the generators of a switched bus are flagged,
and each is reported at its own limit. How a solver splits the reactive power
between several generators of a bus that is still PV is solver dependent.
"""

from typing import Any, Callable, Dict, Tuple

import numpy as np

from gridfm_datakit.network import Network
from gridfm_datakit.utils.idx_bus import BUS_TYPE, PD, PQ, PV, QD
from gridfm_datakit.utils.idx_gen import GEN_BUS, GEN_STATUS, PG, QMAX, QMIN

# A bus total within this of the summed limit counts as at the limit (MVAr)
Q_LIMIT_TOL_MVAR = 1e-3


def q_limit_flags(net: Network, qg: np.ndarray, margin: float) -> np.ndarray:
    """Flag the generators of the PV buses whose total Qg is outside their limits.

    Args:
        net: The network, with its nominal bus types.
        qg: Reactive power of every generator (MVAr), 0 for those out of service.
        margin: How far beyond the summed limit the bus total must be to be flagged
            (MVAr). A negative margin also flags buses that are at their limit.

    Returns:
        int8 array over all generators: +1 for the in-service generators of a PV
        bus above its summed QMAX, -1 below its summed QMIN, 0 otherwise.
    """
    n_buses = net.buses.shape[0]
    on = net.gens[:, GEN_STATUS] > 0
    gen_bus = net.gens[:, GEN_BUS].astype(int)
    # bus ids follow the bus table order, so a bus id is also its row
    at_pv = on & (net.buses[gen_bus, BUS_TYPE] == PV)
    q_bus, qmax_bus, qmin_bus = (
        np.bincount(gen_bus[on], weights=w[on], minlength=n_buses)
        for w in (qg, net.gens[:, QMAX], net.gens[:, QMIN])
    )
    flags = np.zeros(net.gens.shape[0], dtype=np.int8)
    flags[at_pv & (q_bus > qmax_bus + margin)[gen_bus]] = 1
    flags[at_pv & (q_bus < qmin_bus - margin)[gen_bus]] = -1
    return flags


def settle_native_q_limits(net: Network, res: Dict[str, Any]) -> None:
    """Report a natively Q-limited solution like :func:`solve_with_q_limits`.

    lightsim2grid and Open Load Flow switch a bus on the sum of its generators'
    limits but then share the bus reactive power by their own rule, which can
    leave one of the generators beyond its own limit. Each generator of a
    switched bus is set to its own limit, which keeps the bus total.

    Args:
        net: The network that was solved.
        res: A PF result holding dense ``["solution"]["arrays"]`` (see
            ``_solution_arrays``), updated in place, with the flags in
            ``["solution"]["q_limited"]``.
    """
    branch_flows, gen_pq, bus_vmva = res["solution"]["arrays"]
    ids = net.idx_gens_in_service
    qg = np.zeros(net.gens.shape[0])
    qg[ids] = gen_pq[:, 1] * net.baseMVA
    flags = q_limit_flags(net, qg, margin=-Q_LIMIT_TOL_MVAR)
    limit = np.where(flags > 0, net.gens[:, QMAX], net.gens[:, QMIN])
    qg = np.where(flags != 0, limit, qg)
    gen_pq = np.column_stack((gen_pq[:, 0], qg[ids] / net.baseMVA))
    res["solution"]["arrays"] = (branch_flows, gen_pq, bus_vmva)
    res["solution"]["q_limited"] = flags


def _pin(net: Network, pinned: np.ndarray) -> Network:
    """Copy of ``net`` where the buses of the pinned generators are PQ.

    A PQ bus cannot have generators in service, so the pinned generators are
    switched off and their active power and reactive limit are taken off the
    bus load instead.

    Args:
        net: The network to copy.
        pinned: +1 / -1 for the generators fixed at QMAX / QMIN, 0 otherwise.

    Returns:
        The modified copy.
    """
    work = net.copy_for_perturbation()
    idx = np.flatnonzero(pinned)
    bus = net.gens[idx, GEN_BUS].astype(int)
    q = np.where(pinned[idx] > 0, net.gens[idx, QMAX], net.gens[idx, QMIN])
    np.subtract.at(work.buses[:, PD], bus, net.gens[idx, PG])
    np.subtract.at(work.buses[:, QD], bus, q)
    work.buses[bus, BUS_TYPE] = PQ
    work.gens[idx, GEN_STATUS] = 0
    return work


def solve_with_q_limits(
    net: Network,
    solve: Callable[[Network], Tuple[np.ndarray, np.ndarray, np.ndarray, float]],
) -> Dict[str, Any]:
    """Run an AC power flow that respects the generators' reactive limits.

    Solve, pin the generators of every PV bus beyond its summed limit at that
    limit (the bus becomes PQ), and solve again until no new bus is beyond.
    Pinned buses are never released, so this ends after at most one solve more
    than there are PV buses.

    Args:
        net: The network to solve. It is not modified.
        solve: Solves a network and returns ``(branch_flows, gen_pq, bus_vmva,
            solve_time)`` like ``_solution_arrays`` (per unit, radians, in-service
            branches and generators). It raises if the power flow fails.

    Returns:
        A PF result whose ``["solution"]["arrays"]`` is for ``net``, with the per
        generator flags (see :func:`q_limit_flags`) in ``["solution"]["q_limited"]``
        and the total solving time in ``"solve_time"``.
    """
    pinned = np.zeros(net.gens.shape[0], dtype=np.int8)
    ids = net.idx_gens_in_service
    solve_time = 0.0
    while True:
        work = _pin(net, pinned)
        branch_flows, gen_pq, bus_vmva, t = solve(work)
        solve_time += t
        pg = np.zeros(net.gens.shape[0])
        qg = np.zeros(net.gens.shape[0])
        pg[work.idx_gens_in_service] = gen_pq[:, 0] * net.baseMVA
        qg[work.idx_gens_in_service] = gen_pq[:, 1] * net.baseMVA
        is_pinned = pinned != 0
        pg[is_pinned] = net.gens[is_pinned, PG]
        qg[is_pinned] = np.where(
            pinned[is_pinned] > 0,
            net.gens[is_pinned, QMAX],
            net.gens[is_pinned, QMIN],
        )
        new = q_limit_flags(net, qg, margin=Q_LIMIT_TOL_MVAR)
        new[is_pinned] = 0
        if not new.any():
            break
        pinned[new != 0] = new[new != 0]

    return {
        "solution": {
            "per_unit": True,
            "pf": True,
            "arrays": (
                branch_flows,
                np.column_stack((pg[ids], qg[ids])) / net.baseMVA,
                bus_vmva,
            ),
            "q_limited": pinned,
        },
        "solve_time": solve_time,
    }
