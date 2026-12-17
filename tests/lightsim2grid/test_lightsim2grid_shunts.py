"""Shunt perturbations solved by the lightsim2grid power flow.

Lives here rather than in ``tests/test_shunt_perturbation.py`` so that it runs in
the CI job that installs the ``lightsim2grid`` extra.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridfm_datakit import generate_power_flow_data
from gridfm_datakit import lightsim2grid as l2g
from gridfm_datakit.network import load_net_from_file
from gridfm_datakit.utils.power_balance import compute_bus_balance

pytestmark = pytest.mark.skipif(
    not l2g.is_lightsim2grid_available(),
    reason="lightsim2grid is not installed. Install with: pip install gridfm-datakit[lightsim2grid]",
)

_GRID = Path(__file__).parents[1] / "powsybl" / "grids" / "ieee14.m"


def _config(data_dir: Path) -> dict:
    return {
        "network": {
            "name": "ieee14",
            "source": "file",
            "network_dir": str(_GRID.parent),
        },
        "load": {
            "generator": "agg_load_profile",
            "agg_profile": "default",
            "scenarios": 6,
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
        # one bank at bus 9, switched between off and a 30 MVAr capacitor
        "shunt_perturbation": {
            "type": "discrete_steps",
            "sampling": "listed",
            "shunts": [{"bus": 9, "bs_steps_mvar": [0.0, 30.0]}],
            "configurations": [[0], [1]],
        },
        "settings": {
            "num_processes": 1,
            "data_dir": str(data_dir),
            "large_chunk_size": 6,
            "overwrite": True,
            "mode": "pf",
            "include_dc_res": False,
            "enable_solver_logs": False,
            "pf_fast": True,
            "dcpf_fast": True,
            "max_iter": 200,
            "pf_solver": "lightsim2grid",
            "seed": 42,
        },
    }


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


def test_power_flow_uses_the_drawn_shunt_steps(tmp_path):
    net = load_net_from_file(str(_GRID))
    row = net.bus_index_mapping[9]
    config = _config(tmp_path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generate_power_flow_data(config)
    raw = tmp_path / "ieee14" / "raw"
    assert (raw / "error.log").read_text().count("Caught an exception") == 0
    bus = pd.read_parquet(raw / "bus_data.parquet")
    branch = pd.read_parquet(raw / "branch_data.parquet")

    # one sample per load scenario; bus_data stores BS in per unit on baseMVA
    assert bus["scenario"].nunique() == config["load"]["scenarios"]
    at_shunt = bus[bus["bus"] == row].sort_values("scenario")
    assert set(at_shunt["BS"]) == {0.0, 30.0 / net.baseMVA}

    # the solved state balances with the written BS, and not without it
    on = at_shunt["BS"].to_numpy() > 0
    assert np.all(_q_mismatch(bus, branch, row, net.baseMVA).to_numpy() < 1.0)
    ignored = bus.copy()
    ignored["BS"] = 0.0
    assert np.all(_q_mismatch(ignored, branch, row, net.baseMVA).to_numpy()[on] > 10.0)
