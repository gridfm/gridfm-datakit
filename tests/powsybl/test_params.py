"""Tests for gridfm_datakit.powsybl.params module."""

import pytest

import gridfm_datakit.powsybl as powsybl
from gridfm_datakit.powsybl import get_default_lf_params

pytestmark = pytest.mark.skipif(
    not powsybl.is_powsybl_available(),
    reason="pypowsybl is not installed. Install with: pip install gridfm-datakit[powsybl]",
)


def test_default_lf_params_keep_a_single_slack():
    params = get_default_lf_params()
    assert params.distributed_slack is False


def test_default_lf_params_round_trip_the_slack_bus():
    params = get_default_lf_params()
    assert params.read_slack_bus is True
    assert params.write_slack_bus is True


def test_default_lf_params_put_the_slack_on_a_generator():
    params = get_default_lf_params()
    assert params.provider_parameters["slackBusSelectionMode"] == "LARGEST_GENERATOR"


def test_default_lf_params_ignore_reactive_limits():
    """Like the other PF solvers, unless settings.enforce_q_limits is set."""
    params = get_default_lf_params()
    assert params.use_reactive_limits is False
    assert "reactiveLimitsMaxPqPvSwitch" not in params.provider_parameters


def test_lf_params_follow_enforce_q_limits():
    params = get_default_lf_params(enforce_q_limits=True)
    assert params.use_reactive_limits is True
    # a bus switched to PQ is never switched back
    assert params.provider_parameters["reactiveLimitsMaxPqPvSwitch"] == "0"
    assert params.provider_parameters["slackBusSelectionMode"] == "LARGEST_GENERATOR"
