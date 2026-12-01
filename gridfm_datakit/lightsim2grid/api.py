try:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from lightsim2grid import network as lightsim2grid_network

    LIGHTSIM2GRID_AVAILABLE = hasattr(lightsim2grid_network, "init_from_matpower")
except ImportError:
    LIGHTSIM2GRID_AVAILABLE = False
    lightsim2grid_network = None


def is_lightsim2grid_available() -> bool:
    """Check if a lightsim2grid version able to read MATPOWER data is available."""
    return LIGHTSIM2GRID_AVAILABLE


def check_lightsim2grid_available() -> None:
    """Check if lightsim2grid is available, raise ImportError if not."""
    if not LIGHTSIM2GRID_AVAILABLE:
        raise ImportError(
            "A recent lightsim2grid (with lightsim2grid.network.init_from_matpower) "
            "is required for this functionality. "
            "Install it with: pip install gridfm-datakit[lightsim2grid]",
        )


def check_q_limits_available() -> None:
    """Check that lightsim2grid can enforce generator reactive limits (>= 1.3).

    Raises:
        ImportError: If lightsim2grid or its ``ReactiveLimits`` outer loop is missing.
    """
    check_lightsim2grid_available()
    try:
        from lightsim2grid.algorithm import ReactiveLimits  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "settings.enforce_q_limits with pf_solver: lightsim2grid needs "
            "lightsim2grid >= 1.3 (lightsim2grid.algorithm.ReactiveLimits)",
        ) from e
