"""Elements the MATPOWER export leaves out or writes out of service."""

import numpy as np
import pytest

import gridfm_datakit.powsybl as powsybl
from gridfm_datakit.powsybl.convert import update_powsybl
from gridfm_datakit.utils.idx_brch import BR_STATUS, F_BUS, T_BUS
from gridfm_datakit.utils.idx_gen import GEN_BUS, GEN_STATUS

pytestmark = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[powsybl]",
)

_DISCONNECTED_GEN = "B3-G"
_DISCONNECTED_LINE = "L6-11-1"
_DISCONNECTED_LOAD = "B4-L"


@pytest.fixture
def case14_with_disconnections():
    """IEEE 14-bus network with a generator, a line and a load disconnected."""
    import pypowsybl as pp

    pp_net = pp.network.create_ieee14()
    for element_id in (_DISCONNECTED_GEN, _DISCONNECTED_LINE, _DISCONNECTED_LOAD):
        pp_net.disconnect(element_id)
    net = powsybl.from_powsybl(pp_net)
    return net, pp_net, powsybl.build_p2g_maps(net, pp_net)


class TestDisconnectedElements:
    """The maps follow the export, whether it keeps disconnected elements or not."""

    def test_maps_cover_every_row(self, case14_with_disconnections):
        net, _, mapping = case14_with_disconnections
        assert sorted(mapping.gen.values()) == list(range(net.gens.shape[0]))
        assert sorted(mapping.branch.values()) == list(range(net.branches.shape[0]))

    def test_disconnected_rows_are_out_of_service(self, case14_with_disconnections):
        net, _, mapping = case14_with_disconnections
        if _DISCONNECTED_GEN in mapping.gen:
            assert net.gens[mapping.gen[_DISCONNECTED_GEN], GEN_STATUS] == 0
        if _DISCONNECTED_LINE in mapping.branch:
            assert net.branches[mapping.branch[_DISCONNECTED_LINE], BR_STATUS] == 0

    def test_gen_map_follows_gen_buses(self, case14_with_disconnections):
        net, pp_net, mapping = case14_with_disconnections
        bus_id = pp_net.get_generators()["bus_id"]
        for pp_gen_id, row in mapping.gen.items():
            if pp_gen_id != _DISCONNECTED_GEN:
                assert int(mapping.bus[bus_id[pp_gen_id]]) == int(
                    net.gens[row, GEN_BUS],
                )

    def test_branch_map_follows_end_buses(self, case14_with_disconnections):
        net, pp_net, mapping = case14_with_disconnections
        ends = pp_net.get_branches()[["bus1_id", "bus2_id"]]
        for pp_branch_id, row in mapping.branch.items():
            if pp_branch_id != _DISCONNECTED_LINE:
                bus1, bus2 = ends.loc[pp_branch_id]
                assert int(mapping.bus[bus1]) == int(net.branches[row, F_BUS])
                assert int(mapping.bus[bus2]) == int(net.branches[row, T_BUS])

    def test_power_flow_round_trip(self, case14_with_disconnections):
        import pypowsybl as pp

        net, pp_net, mapping = case14_with_disconnections
        update_powsybl(pp_net, net, mapping)
        assert not pp_net.get_generators()["connected"][_DISCONNECTED_GEN]
        assert not pp_net.get_loads()["connected"][_DISCONNECTED_LOAD]
        assert not pp_net.get_lines()["connected1"][_DISCONNECTED_LINE]
        pf_metadata = pp.loadflow.run_ac(pp_net)
        res = powsybl.get_pf_res(pp_net, 0.0, pf_metadata, mapping)
        assert len(res["solution"]["gen"]) == int(net.gens[:, GEN_STATUS].sum())
        assert len(res["solution"]["branch"]) == net.branches.shape[0]


def test_disconnected_line_next_to_three_winding_transformer():
    """Rows the export writes after the 2-winding transformers shift no branch."""
    import pypowsybl as pp

    pp_net = pp.network.create_micro_grid_be_network()
    line = pp_net.get_lines().index[0]
    pp_net.disconnect(line)
    net = powsybl.from_powsybl(pp_net)
    mapping = powsybl.build_p2g_maps(net, pp_net)
    ends = pp_net.get_branches()[["bus1_id", "bus2_id"]]
    for pp_branch_id, row in mapping.branch.items():
        if pp_branch_id != line:
            bus1, bus2 = ends.loc[pp_branch_id]
            assert int(mapping.bus[bus1]) == int(net.branches[row, F_BUS])
            assert int(mapping.bus[bus2]) == int(net.branches[row, T_BUS])
    if line in mapping.branch:
        assert net.branches[mapping.branch[line], BR_STATUS] == 0


def test_update_keeps_the_loads_next_to_skipped_buses():
    """A network whose LCC line leads to buses the export skips round-trips."""
    import pypowsybl as pp

    pp_net = pp.network.create_four_substations_node_breaker_network()
    net = powsybl.from_powsybl(pp_net)
    mapping = powsybl.build_p2g_maps(net, pp_net)
    pp_net.per_unit = False
    before = pp_net.get_loads()[["p0", "q0"]].copy()
    update_powsybl(pp_net, net, mapping)
    pp_net.per_unit = False
    assert np.allclose(pp_net.get_loads()[["p0", "q0"]], before)


def test_branch_row_of_another_branch_raises():
    """A branch row with other end buses is refused."""
    import pypowsybl as pp

    pp_net = pp.network.create_ieee14()
    net = powsybl.from_powsybl(pp_net)
    net.branches[[0, 5]] = net.branches[[5, 0]]
    with pytest.raises(ValueError, match="does not describe pypowsybl branch"):
        powsybl.build_p2g_maps(net, pp_net)


def test_out_of_service_row_of_a_connected_branch_raises():
    """A connected branch refuses a row written out of service."""
    import pypowsybl as pp

    pp_net = pp.network.create_ieee14()
    net = powsybl.from_powsybl(pp_net)
    net.branches[0, BR_STATUS] = 0
    with pytest.raises(ValueError, match="does not describe pypowsybl branch"):
        powsybl.build_p2g_maps(net, pp_net)


def _assert_rows_follow_ends(net, pp_net, mapping, skip):
    ends = pp_net.get_branches()[["bus1_id", "bus2_id"]]
    for pp_branch_id, row in mapping.branch.items():
        if pp_branch_id != skip:
            bus1, bus2 = ends.loc[pp_branch_id]
            assert int(mapping.bus[bus1]) == int(net.branches[row, F_BUS])
            assert int(mapping.bus[bus2]) == int(net.branches[row, T_BUS])


@pytest.mark.parametrize(
    ("branch", "side"),
    [
        pytest.param("NO_N_1", None, id="line-before-its-parallel-twin"),
        pytest.param("NO_N_2", 1, id="line-after-its-parallel-twin-open-at-end-1"),
        pytest.param("S_SO_1", 2, id="line-open-at-end-2"),
        pytest.param("SE_NE_2", None, id="last-line"),
        pytest.param("NE_NO_1", None, id="transformer-last-branch"),
        pytest.param("NE_NO_1", 1, id="transformer-open-at-end-1"),
        pytest.param("NE_NO_1", 2, id="transformer-open-at-end-2"),
    ],
)
def test_node_breaker_branch_with_an_open_end(branch, side):
    """An open end of a node-breaker branch shifts no row."""
    import pypowsybl as pp

    pp_net = pp.network.create_metrix_tutorial_six_buses_network()
    if side is None:
        pp_net.disconnect(branch)
    else:
        pp_net.update_branches(id=branch, **{f"connected{side}": False})
    net = powsybl.from_powsybl(pp_net)
    mapping = powsybl.build_p2g_maps(net, pp_net)
    assert sorted(mapping.branch.values()) == list(range(net.branches.shape[0]))
    _assert_rows_follow_ends(net, pp_net, mapping, skip=branch)
    if branch in mapping.branch:
        assert net.branches[mapping.branch[branch], BR_STATUS] == 0
    pf_metadata = pp.loadflow.run_ac(pp_net, powsybl.get_default_lf_params())
    res = powsybl.get_pf_res(pp_net, 0.0, pf_metadata, mapping)
    assert len(res["solution"]["branch"]) == net.branches.shape[0]


@pytest.mark.parametrize("open_tie_line", [None, "NHV1_NHV2_1"])
def test_tie_lines_take_their_rows(open_tie_line):
    """The export writes tie lines between the lines and the transformers."""
    import pypowsybl as pp

    pp_net = pp.network.create_eurostag_tutorial_example1_with_tie_lines_and_areas()
    if open_tie_line:
        pp_net.update_branches(id=open_tie_line, connected1=False, connected2=False)
    net = powsybl.from_powsybl(pp_net)
    mapping = powsybl.build_p2g_maps(net, pp_net)
    assert sorted(mapping.branch.values()) == list(range(net.branches.shape[0]))
    _assert_rows_follow_ends(net, pp_net, mapping, skip=open_tie_line)
    update_powsybl(pp_net, net, mapping)
    pf_metadata = pp.loadflow.run_ac(pp_net, powsybl.get_default_lf_params())
    res = powsybl.get_pf_res(pp_net, 0.0, pf_metadata, mapping)
    assert len(res["solution"]["branch"]) == net.branches.shape[0]


def test_branch_with_both_ends_on_one_bus_has_no_row():
    """The export leaves out a line between two coupled busbar sections."""
    import pypowsybl as pp

    pp_net = pp.network.create_metrix_tutorial_six_buses_network()
    pp.network.create_line_bays(
        pp_net,
        id="S_LOOP",
        r=1.0,
        x=10.0,
        g1=0.0,
        b1=0.0,
        g2=0.0,
        b2=0.0,
        bus_or_busbar_section_id_1="SS1_1",
        position_order_1=200,
        bus_or_busbar_section_id_2="SS1_mnv",
        position_order_2=210,
    )
    net = powsybl.from_powsybl(pp_net)
    mapping = powsybl.build_p2g_maps(net, pp_net)
    assert "S_LOOP" not in mapping.branch
    assert sorted(mapping.branch.values()) == list(range(net.branches.shape[0]))
    _assert_rows_follow_ends(net, pp_net, mapping, skip=None)
