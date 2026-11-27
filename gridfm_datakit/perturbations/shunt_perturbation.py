"""Discrete step perturbations of switchable bus shunts.

Capacitor and reactor banks are switched in discrete steps. The generators in
this module turn every input network into one variant per step configuration,
writing the selected values into the bus table. Values follow the MATPOWER
convention and are absolute (they replace the bus value, they are not added to
it): ``BS`` is the reactive power injected at V = 1 p.u. in MVAr (positive for
a capacitor, negative for a reactor) and ``GS`` the active power consumed at
V = 1 p.u. in MW.
"""

from abc import ABC, abstractmethod
from typing import Any, Generator, List, Mapping, Optional, Sequence

import numpy as np

from gridfm_datakit.network import Network
from gridfm_datakit.utils.idx_bus import BS, GS


class ShuntGenerator(ABC):
    """Abstract base class for perturbations of bus shunts."""

    @abstractmethod
    def generate(
        self,
        example_generator: Generator[Network, None, None],
    ) -> Generator[Network, None, None]:
        """Generate shunt perturbations.

        Args:
            example_generator: A generator producing the examples to which shunt
                perturbations are applied.

        Yields:
            A shunt-perturbed example.
        """


class NoShuntPerturbationGenerator(ShuntGenerator):
    """Generator that yields the examples unchanged."""

    def generate(
        self,
        example_generator: Generator[Network, None, None],
    ) -> Generator[Network, None, None]:
        """Yield the original examples without any perturbation.

        Args:
            example_generator: A generator producing the examples.

        Yields:
            The examples produced by ``example_generator``.
        """
        yield from example_generator


class DiscreteShuntStepGenerator(ShuntGenerator):
    """Set switchable shunts to one of their discrete steps.

    Every input example yields one variant per step configuration. A step
    configuration holds one step index per shunt bank.

    With ``sampling="uniform"``, ``n_shunt_variants`` configurations are drawn
    per example, each step index uniformly and independently (with
    replacement, so two variants of one example may coincide). The draws use
    the global NumPy random state, so the seed handling of the pipeline applies.

    With ``sampling="listed"``, every configuration of ``configurations`` is
    applied to every example, in order, and nothing random is drawn.
    """

    def __init__(
        self,
        base_net: Network,
        shunts: Sequence[Mapping[str, Any]],
        sampling: str,
        n_shunt_variants: Optional[int] = None,
        configurations: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        """Initialize the discrete shunt step generator.

        Args:
            base_net: The base network, used to locate the shunt buses.
            shunts: One mapping per shunt bank with keys ``bus`` (bus number as
                in the case file), ``bs_steps_mvar`` (the BS value of every
                step) and optionally ``gs_steps_mw`` (the GS value of every
                step, same length; GS is left unchanged when absent).
            sampling: ``"uniform"`` or ``"listed"``.
            n_shunt_variants: Number of configurations drawn per example.
                Required with ``"uniform"``, not allowed with ``"listed"``.
            configurations: Step index of every shunt bank, one row per
                configuration. Required with ``"listed"``, not allowed with
                ``"uniform"``.

        Raises:
            ValueError: If a bus is unknown or repeated, the steps of a bank are
                empty or inconsistent, or the sampling arguments do not match
                ``sampling``.
        """
        if len(shunts) == 0:
            raise ValueError("at least one shunt bank is required")

        self.rows: List[int] = []
        self.bs_steps: List[np.ndarray] = []
        self.gs_steps: List[Optional[np.ndarray]] = []
        for shunt in shunts:
            bus = int(shunt["bus"])
            if bus not in base_net.bus_index_mapping:
                raise ValueError(f"shunt bus {bus} is not a bus of the network")
            row = base_net.bus_index_mapping[bus]
            if row in self.rows:
                raise ValueError(f"shunt bus {bus} is listed more than once")
            bs_steps = np.asarray(shunt["bs_steps_mvar"], dtype=float)
            if bs_steps.ndim != 1 or bs_steps.size == 0:
                raise ValueError(
                    f"shunt bus {bus}: bs_steps_mvar must be a non-empty list",
                )
            gs_values = shunt.get("gs_steps_mw")
            gs_steps = None
            if gs_values is not None:
                gs_steps = np.asarray(gs_values, dtype=float)
                if gs_steps.shape != bs_steps.shape:
                    raise ValueError(
                        f"shunt bus {bus}: gs_steps_mw must have as many steps as bs_steps_mvar",
                    )
            self.rows.append(row)
            self.bs_steps.append(bs_steps)
            self.gs_steps.append(gs_steps)

        n_steps = np.array([steps.size for steps in self.bs_steps])
        if sampling == "uniform":
            if n_shunt_variants is None or n_shunt_variants < 1:
                raise ValueError("uniform sampling requires n_shunt_variants >= 1")
            if configurations is not None:
                raise ValueError("configurations is only used with listed sampling")
            self.configurations = None
        elif sampling == "listed":
            if n_shunt_variants is not None:
                raise ValueError("n_shunt_variants is only used with uniform sampling")
            if configurations is None or len(configurations) == 0:
                raise ValueError(
                    "listed sampling requires a non-empty configurations list",
                )
            table = np.asarray(configurations)
            if table.ndim != 2 or table.shape[1] != len(self.rows):
                raise ValueError(
                    "every configuration must give one step index per shunt bank",
                )
            if not np.issubdtype(table.dtype, np.integer):
                raise ValueError("configuration step indices must be integers")
            if np.any(table < 0) or np.any(table >= n_steps):
                raise ValueError("configuration step index out of range")
            self.configurations = table.astype(int)
        else:
            raise ValueError(f"Unknown shunt sampling: {sampling!r}")

        self.sampling = sampling
        self.n_shunt_variants = n_shunt_variants
        self._n_steps = n_steps

    def _draw_configurations(self) -> np.ndarray:
        """Return the step configurations to apply to one example.

        Returns:
            Array of shape (n_configurations, n_shunts) of step indices.
        """
        if self.configurations is not None:
            return self.configurations
        return np.column_stack(
            [np.random.randint(n, size=self.n_shunt_variants) for n in self._n_steps],
        )

    def generate(
        self,
        example_generator: Generator[Network, None, None],
    ) -> Generator[Network, None, None]:
        """Yield one copy of every example per step configuration.

        Args:
            example_generator: A generator producing the examples.

        Yields:
            A copy of an example with the shunt banks set to the steps of one
            configuration.
        """
        for example in example_generator:
            for configuration in self._draw_configurations():
                variant = example.copy_for_perturbation()
                for j, step in enumerate(configuration):
                    row = self.rows[j]
                    variant.buses[row, BS] = self.bs_steps[j][step]
                    if self.gs_steps[j] is not None:
                        variant.buses[row, GS] = self.gs_steps[j][step]
                yield variant
