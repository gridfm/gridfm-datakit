"""Default load flow parameters for power system simulations."""

from .api import pypowsybl as pp


def get_default_lf_params(enforce_q_limits: bool = False):
    """
    Get default load flow parameters for Open Load Flow solver.

    Args:
        enforce_q_limits: Respect the generators' reactive limits
            (``settings.enforce_q_limits``). Off, every PV bus is held at its
            voltage set point like the other PF solvers do, whereas pypowsybl's
            own default applies the limits. On, a bus switched to PQ is never
            switched back. Open Load Flow also limits the slack generators;
            :func:`~gridfm_datakit.powsybl.convert.free_slack_reactive_limits`
            lifts their limits to match the other solvers.

    Returns:
        pp.loadflow.Parameters: Default configuration
    """

    # Deactivating slack distribution to be coherent with existing gridfm_datakit's workflow.
    # If a single slack is specified, it will be used.
    # Otherwise, (e.g. a network initially configured for distributed slack),
    # the bus with the largest generator will be selected as single slack.

    # By default, powsybl selects the most meshed bus as slack to ease branch-related convergence.
    # It could be a bus without any generator.
    # The gridfm's power flow data processing expects the slack to be associated with a generator,
    # hence the choice of the bus with the largest generator as slack to avoid conflict.
    provider_params = {
        "slackBusSelectionMode": "LARGEST_GENERATOR",  # default: MOST_MESHED
    }
    if enforce_q_limits:
        # same rule as the other solvers: a bus switched to PQ stays PQ
        provider_params["reactiveLimitsMaxPqPvSwitch"] = "0"
    return pp.loadflow.Parameters(
        distributed_slack=False,
        read_slack_bus=True,
        write_slack_bus=True,
        use_reactive_limits=enforce_q_limits,
        provider_parameters=provider_params,
    )
