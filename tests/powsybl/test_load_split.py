"""Several pypowsybl loads on one bus share the bus load."""

import numpy as np
import pytest

import gridfm_datakit.powsybl as powsybl
from gridfm_datakit.powsybl.convert import update_powsybl
from gridfm_datakit.utils.idx_bus import PD, QD

pytestmark = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[powsybl]",
)


class TestSeveralLoadsOnOneBus:
    """from_powsybl sums the loads of a bus, update_powsybl splits it back."""

    @pytest.mark.parametrize("battery", [False, True])
    def test_update_keeps_every_load(self, battery):
        import pypowsybl as pp

        pp_net = pp.network.create_ieee14()
        pp_net.create_loads(
            id="B4-L2",
            voltage_level_id="VL4",
            bus_id="B4",
            p0=10.0,
            q0=2.0,
        )
        if battery:
            pp_net.create_batteries(
                id="B4-BAT",
                voltage_level_id="VL4",
                bus_id="B4",
                target_p=4.0,
                target_q=1.0,
                min_p=-10.0,
                max_p=10.0,
            )
        net = powsybl.from_powsybl(pp_net)
        mapping = powsybl.build_p2g_maps(net, pp_net)
        pp_net.per_unit = False
        before = pp_net.get_loads()[["p0", "q0"]].copy()
        update_powsybl(pp_net, net, mapping)
        pp_net.per_unit = False
        after = pp_net.get_loads()[["p0", "q0"]]
        assert np.allclose(after.loc[before.index], before)

    @pytest.mark.parametrize("battery", [False, True])
    def test_update_splits_a_perturbed_bus_load_in_proportion(self, battery):
        import pypowsybl as pp

        pp_net = pp.network.create_ieee14()
        pp_net.create_loads(
            id="B4-L2",
            voltage_level_id="VL4",
            bus_id="B4",
            p0=10.0,
            q0=2.0,
        )
        if battery:
            pp_net.create_batteries(
                id="B4-BAT",
                voltage_level_id="VL4",
                bus_id="B4",
                target_p=4.0,
                target_q=1.0,
                min_p=-10.0,
                max_p=10.0,
            )
        net = powsybl.from_powsybl(pp_net)
        mapping = powsybl.build_p2g_maps(net, pp_net)
        pp_net.per_unit = False
        before = pp_net.get_loads().loc[["B4-L", "B4-L2"], ["p0", "q0"]]
        row = int(mapping.bus["VL4_0"])
        net.buses[row, PD] *= 1.5
        net.buses[row, QD] *= 0.5
        update_powsybl(pp_net, net, mapping)
        pp_net.per_unit = False
        after = pp_net.get_loads().loc[["B4-L", "B4-L2"], ["p0", "q0"]]
        totals = net.buses[row, [PD, QD]] + mapping.folded.get("VL4_0", (0.0, 0.0))
        for column, total in zip(("p0", "q0"), totals):
            assert np.isclose(after[column].sum(), total)
            assert np.allclose(
                after[column] / after[column].sum(),
                before[column] / before[column].sum(),
            )

    def test_update_splits_the_load_of_a_bus_without_load_equally(self):
        import pypowsybl as pp

        pp_net = pp.network.create_ieee14()
        pp_net.create_loads(
            id=["B7-L1", "B7-L2"],
            voltage_level_id=["VL7", "VL7"],
            bus_id=["B7", "B7"],
            p0=[0.0, 0.0],
            q0=[0.0, 0.0],
        )
        net = powsybl.from_powsybl(pp_net)
        mapping = powsybl.build_p2g_maps(net, pp_net)
        net.buses[int(mapping.bus["VL7_0"]), [PD, QD]] = [12.0, 4.0]
        update_powsybl(pp_net, net, mapping)
        pp_net.per_unit = False
        after = pp_net.get_loads().loc[["B7-L1", "B7-L2"], ["p0", "q0"]]
        assert np.allclose(after, [[6.0, 2.0], [6.0, 2.0]])
