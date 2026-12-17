import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from importlib import resources
from abc import ABC, abstractmethod
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from copy import deepcopy
from dataclasses import dataclass
from multiprocessing import Pool
from gridfm_datakit.network import Network
from gridfm_datakit.process.process_network import init_julia
from gridfm_datakit.utils.random_seed import custom_seed
from typing import Tuple, Any, Dict, Optional


@dataclass(frozen=True)
class LinearReactivePower:
    r"""Reactive demand that follows active demand linearly around the base case.

    For a load with base values $(p, q)$ and perturbed active power
    $\tilde{p} = p \cdot f$:

    $$
    \tilde{q} = q + \left(a + b \, \frac{q}{p}\right)(\tilde{p} - p)
    + s \, |p| \, z, \qquad z \sim \mathcal{N}(0, 1)
    $$

    It is evaluated as $q + (a p + b q)(f - 1) + s |p| z$, which is the same
    expression without the division, so loads with $p = 0$ need no special case.

    The default coefficients were fitted on measurements of one grid (New Zealand, 2024)
    and depend on that dataset. See the load scenarios page of the manual.

    Args:
        base_slope: $a$, slope of reactive against active power at unity power factor.
        tan_phi_slope: $b$, increase of that slope per unit of $q / p$.
        noise_std: $s$, standard deviation of the noise as a fraction of $|p|$.
    """

    base_slope: float = 0.24
    tan_phi_slope: float = 0.24
    noise_std: float = 0.052

    def sensitivity(self, p_ref: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
        """Return the change in reactive power per unit change of the load factor.

        Args:
            p_ref: Base active power of each load.
            q_ref: Base reactive power of each load.

        Returns:
            numpy.ndarray: Array with the shape of ``p_ref``.
        """
        return self.base_slope * p_ref + self.tan_phi_slope * q_ref


def _find_largest_scaling_factor_worker(
    args: Tuple[
        Network,
        float,
        float,
        float,
        bool,
        int,
        Optional[Dict[str, Any]],
        Optional[LinearReactivePower],
    ],
) -> float:
    (
        net,
        max_scaling,
        step_size,
        start,
        change_reactive_power,
        max_iter,
        coinhsl,
        reactive_power_model,
    ) = args

    net = deepcopy(net)
    # Get reference values from Network class (PD and QD columns)
    p_ref = net.Pd.copy()  # Active power demand
    q_ref = net.Qd.copy()  # Reactive power demand
    u = start
    converged = True

    print("Finding upper limit u .", end="", flush=True)

    # Initialize Julia interface once before the loop
    import tempfile
    import os

    jl = init_julia(max_iter=max_iter, solver_log_dir=None, coinhsl=coinhsl)

    while (u <= max_scaling) and converged:
        # Update load values in the Network using properties
        net.Pd = p_ref * u
        if reactive_power_model is not None:
            # Noise-free reactive demand of the scenarios at this scaling
            net.Qd = q_ref + reactive_power_model.sensitivity(p_ref, q_ref) * (u - 1)
        elif change_reactive_power:
            net.Qd = q_ref * u
        else:
            net.Qd = q_ref  # Keep original QD

        # Create a temporary file for the MATPOWER case
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".m",
            delete=False,
        ) as temp_file:
            temp_filename = temp_file.name

        try:
            # Write network to MATPOWER case file
            net.to_mpc(temp_filename)

            # Run OPF using the initialized Julia interface
            result = jl.run_opf(temp_filename)
            u += step_size
            print(".", end="", flush=True)

            if str(result["termination_status"]) != "LOCALLY_SOLVED":
                if u == start:
                    raise RuntimeError(
                        f"OPF did not converge for starting u={u:.3f}",
                    )
                print(
                    f"\nOPF did not converge for u={u:.3f}. Using u={u - step_size:.3f} for upper limit",
                    flush=True,
                )
                u -= step_size
                converged = False

        finally:
            # Clean up temporary file
            if os.path.exists(temp_filename):
                os.unlink(temp_filename)

    return u


def load_scenarios_to_df(scenarios: np.ndarray) -> pd.DataFrame:
    """Converts load scenarios array to a DataFrame.

    Args:
        scenarios: 3D numpy array of shape (n_loads, n_scenarios, 2) containing p_mw and q_mvar values.

    Returns:
        DataFrame with columns: load_scenario, load, p_mw, q_mvar.
    """
    n_loads = scenarios.shape[0]
    n_scenarios = scenarios.shape[1]

    # Flatten the array
    reshaped_array = scenarios.reshape((-1, 2), order="F")

    # Create a DataFrame
    df = pd.DataFrame(reshaped_array, columns=["p_mw", "q_mvar"])

    # Create load_scenario and bus columns
    load_idx = np.tile(np.arange(n_loads), n_scenarios)
    scenarios_idx = np.repeat(np.arange(n_scenarios), n_loads)

    df.insert(0, "load_scenario", scenarios_idx)
    df.insert(1, "load", load_idx)

    return df


def plot_load_scenarios_combined(df: pd.DataFrame, output_file: str) -> None:
    """Generates a combined plot of active and reactive power load scenarios.

    Creates a two-subplot figure with p_mw and q_mvar plots, one line per bus.

    Args:
        df: DataFrame containing load scenarios with columns: load_scenario, load, p_mw, q_mvar.
        output_file: Path where the HTML plot file should be saved.
    """
    # Create subplots
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("p_mw", "q_mvar"),
    )

    # Add p_mw plot
    for load in df["load"].unique():
        df_load = df[df["load"] == load]
        fig.add_trace(
            go.Scatter(
                x=df_load["load_scenario"],
                y=df_load["p_mw"],
                mode="lines",
                name=f"Load {load} p_mw",
            ),
            row=1,
            col=1,
        )

    # Add q_mvar plot
    for load in df["load"].unique():
        df_load = df[df["load"] == load]
        fig.add_trace(
            go.Scatter(
                x=df_load["load_scenario"],
                y=df_load["q_mvar"],
                mode="lines",
                name=f"Load {load} q_mvar",
            ),
            row=2,
            col=1,
        )

    # Update layout
    fig.update_layout(height=800, width=1500, title_text="Load Scenarios")

    # Save the combined plot to an HTML file
    fig.write_html(output_file)


class LoadScenarioGeneratorBase(ABC):
    """Abstract base class for load scenario generators.

    This class defines the interface and common functionality for generating
    load scenarios for power grid networks.
    """

    @abstractmethod
    def __call__(
        self,
        net: Network,
        n_scenarios: int,
        scenario_log: str,
        max_iter: int,
        seed: int,
        *,
        coinhsl: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Generates load scenarios for a power network.

        Args:
            net: The power network.
            n_scenarios: Number of scenarios to generate.
            scenario_log: Path to log file for scenario generation details.
            max_iter: Maximum iterations for the OPF solver.
            seed: Global random seed for reproducibility.
            coinhsl: Optional CoinHSL settings for load-scaling OPF solves.
        Returns:
            numpy.ndarray: Array of shape (n_loads, n_scenarios, 2) containing p_mw and q_mvar values.
        """
        pass

    @staticmethod
    def interpolate_row(row: np.ndarray, data_points: int) -> np.ndarray:
        """Interpolates a row of data to match the desired number of data points.

        Args:
            row: Input data array to interpolate.
            data_points: Number of points in the output array.

        Returns:
            numpy.ndarray: Interpolated data array of length data_points.
        """
        if np.all(row == 0):
            return np.zeros(data_points)
        x_original = np.linspace(1, len(row), len(row))
        x_target = np.linspace(1, len(row), data_points)
        return interp1d(x_original, row, kind="linear")(x_target)

    @staticmethod
    def find_largest_scaling_factor(
        net: Network,
        max_scaling: float,
        step_size: float,
        start: float,
        change_reactive_power: bool,
        max_iter: int,
        coinhsl: Optional[Dict[str, Any]] = None,
        reactive_power_model: Optional[LinearReactivePower] = None,
    ) -> Tuple[Pool, Any]:
        """Finds the largest load scaling factor that maintains OPF convergence.

        Args:
            net: The power network.
            max_scaling: Maximum scaling factor to try.
            step_size: Increment for scaling factor search.
            start: Starting scaling factor.
            change_reactive_power: Whether to scale reactive power.
            max_iter: Maximum iterations for the OPF solver.
            coinhsl: Optional CoinHSL settings for the OPF solver.
            reactive_power_model: Optional linear model of reactive demand. When given,
                it replaces the joint scaling of active and reactive power.

        Returns:
            float: Largest scaling factor that maintains OPF convergence.

        Raises:
            RuntimeError: If OPF does not converge for the starting value.
        """
        pool = Pool(processes=1)
        result = pool.apply_async(
            _find_largest_scaling_factor_worker,
            (
                (
                    net,
                    max_scaling,
                    step_size,
                    start,
                    change_reactive_power,
                    max_iter,
                    coinhsl,
                    reactive_power_model,
                ),
            ),
        )
        return pool, result

    @staticmethod
    def min_max_scale(series: np.ndarray, new_min: float, new_max: float) -> np.ndarray:
        """Scales a series of values to a new range using min-max normalization.

        Args:
            series: Input data array to scale.
            new_min: Minimum value of the output range.
            new_max: Maximum value of the output range.

        Returns:
            numpy.ndarray: Scaled data array.
        """
        old_min, old_max = np.min(series), np.max(series)
        if old_max == old_min:
            return np.ones_like(series) * new_min
        else:
            return new_min + (series - old_min) * (new_max - new_min) / (
                old_max - old_min
            )


class LoadScenariosFromAggProfile(LoadScenarioGeneratorBase):
    r"""
    Generates load scenarios by scaling an aggregated load profile and adding local noise.

    **Overview**

    This generator uses an aggregated load profile (a time series of normalized demand values)
    to simulate realistic variations in load over time. The process includes:

    1. Determining an upper bound `u` for load scaling such that the network still
       supports a feasible optimal power flow (OPF) solution.
    2. Setting the lower bound $l = (1 - \text{global\textunderscore range}) \cdot u$.
    3. Min-max scaling the aggregate profile to the interval \([l, u]\).
    4. Applying this global scaling factor to each load's nominal value with additive uniform noise.

    **Mathematical Model**

    Let:

    - $n$: Number of loads ($i \in \{1, \dots, n\}$)

    - $K$: Number of scenarios ($k \in \{1, \dots, K\}$)

    - $(p, q) \in (\mathbb{R}_{\geq 0}^n)^2$: Nominal active/reactive loads

    - $\text{agg}^k$: Aggregated load profile value at time step $k$

    - $u$: Maximum feasible global scaling factor (from OPF)

    - $l = (1 - \text{global\textunderscore range}) \cdot u$: Minimum global scaling factor

    - $\text{ref}^k = \text{MinMaxScale}(\text{agg}^k, [l, u])$: Scaled aggregate profile

    - $\varepsilon_i^k \sim \mathcal{U}(1 - \sigma, 1 + \sigma)$: Active power noise

    - $\eta_i^k \sim \mathcal{U}(1 - \sigma, 1 + \sigma)$: Reactive power noise (if enabled)

    Then for each load $i$ and scenario $k$:

    For each load $i$ and scenario $k$:
    $$
    \tilde{p}_i^k = p_i \cdot \text{ref}^k \cdot \varepsilon_i^k
    $$

    $$
    \tilde{q}_i^k =
    \begin{cases}
    q_i \cdot \text{ref}^k \cdot \eta_i^k & \text{if } \texttt{change\textunderscore reactive\textunderscore power} = \texttt{True} \\
    q_i & \text{otherwise}
    \end{cases}
    $$

    When `reactive_power_model` is given, reactive power follows
    `LinearReactivePower` instead.

    **Notes**

    - The upper bound `u` is automatically determined by gradually increasing the base load and solving the OPF until it fails.

    - The lower bound `l` is computed as a relative percentage (1-`global_range`) of `u`.

    - Noise helps simulate local variability across loads within a global trend.
    """

    def __init__(
        self,
        agg_load_name: str,
        sigma: float,
        change_reactive_power: bool,
        global_range: float,
        max_scaling_factor: float,
        step_size: float,
        start_scaling_factor: float,
        reactive_power_model: Optional[LinearReactivePower] = None,
    ):
        """Initializes the load scenario generator.

        Args:
            agg_load_name: Name of the aggregated load profile file.
            sigma: Standard deviation for noise addition.
            change_reactive_power: Whether to scale reactive power.
            global_range: Range for scaling factor.
            max_scaling_factor: Maximum scaling factor to try.
            step_size: Increment for scaling factor search.
            start_scaling_factor: Starting scaling factor.
            reactive_power_model: Optional linear model of reactive demand. If None,
                reactive power is scaled by the same global factor as active power.

        Raises:
            ValueError: If a reactive power model is given while reactive power is kept fixed.
        """
        if reactive_power_model is not None and not change_reactive_power:
            raise ValueError(
                "reactive_power_model requires change_reactive_power to be true",
            )
        self.agg_load_name = agg_load_name
        self.sigma = sigma
        self.change_reactive_power = change_reactive_power
        self.global_range = global_range
        self.max_scaling_factor = max_scaling_factor
        self.step_size = step_size
        self.start_scaling_factor = start_scaling_factor
        self.reactive_power_model = reactive_power_model

    def __call__(
        self,
        net: Network,
        n_scenarios: int,
        scenarios_log: str,
        max_iter: int,
        seed: int,
        *,
        coinhsl: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Generates load profiles based on aggregated load data.

        Args:
            net: The power network.
            n_scenarios: Number of scenarios to generate.
            scenarios_log: Path to log file for scenario generation details.
            max_iter: Maximum iterations for the OPF solver.
            seed: Global random seed for reproducibility.
            coinhsl: Optional CoinHSL settings for load-scaling OPF solves.
        Returns:
            numpy.ndarray: Array of shape (n_loads, n_scenarios, 2) containing p_mw and q_mvar values.

        Raises:
            ValueError: If start_scaling_factor is less than global_range.
        """
        if (
            self.start_scaling_factor - self.global_range * self.start_scaling_factor
            < 0
        ):
            raise ValueError(
                "The start scaling factor must be larger than the global range.",
            )

        pool, async_result = self.find_largest_scaling_factor(
            net,
            max_scaling=self.max_scaling_factor,
            step_size=self.step_size,
            start=self.start_scaling_factor,
            change_reactive_power=self.change_reactive_power,
            max_iter=max_iter,
            coinhsl=coinhsl,
            reactive_power_model=self.reactive_power_model,
        )

        try:
            # wait for the worker to finish and fetch numeric result
            u = async_result.get(timeout=None)
        finally:
            pool.close()
            pool.join()

        lower = (
            u - self.global_range * u
        )  # The lower bound used to be set as e.g. u - 40%, while now it is set as u - 40% of u

        with open(scenarios_log, "a", encoding="utf-8") as f:
            f.write("u=" + str(u) + "\n")
            f.write("l=" + str(lower) + "\n")

        agg_load_path = resources.files("gridfm_datakit.load_profiles").joinpath(
            f"{self.agg_load_name}.csv",
        )
        agg_load = pd.read_csv(agg_load_path).to_numpy()
        agg_load = agg_load.reshape(agg_load.shape[0])
        ref_curve = self.min_max_scale(agg_load, lower, u)
        print("min, max of ref_curve: {}, {}".format(ref_curve.min(), ref_curve.max()))
        print("l, u: {}, {}".format(lower, u))

        p_mw_array = net.Pd.copy()  # note that we do use buses that have 0 load, but since we only perturb the load by multiplying it by a factor, it will still be 0
        q_mvar_array = net.Qd.copy()

        # if the number of requested scenarios is smaller than the number of timesteps in the load profile, we cut the load profile
        if n_scenarios <= ref_curve.shape[0]:
            print(
                "cutting the load profile (original length: {}, requested length: {})".format(
                    ref_curve.shape[0],
                    n_scenarios,
                ),
            )
            ref_curve = ref_curve[:n_scenarios]
        # if it is larger, we interpolate it
        else:
            print(
                "interpolating the load profile (original length: {}, requested length: {})".format(
                    ref_curve.shape[0],
                    n_scenarios,
                ),
            )
            ref_curve = self.interpolate_row(ref_curve, data_points=n_scenarios)

        # Use custom_seed context manager to temporarily set seed for noise generation
        profile_shape = (p_mw_array.size, ref_curve.size)
        load_profiles = np.empty((*profile_shape, 2), dtype=np.float64)
        with custom_seed(seed):
            np.multiply(
                p_mw_array[:, np.newaxis],
                ref_curve,
                out=load_profiles[:, :, 0],
            )
            noise = np.random.uniform(
                1 - self.sigma,
                1 + self.sigma,
                size=profile_shape,
            )  # Add uniform noise
            load_profiles[:, :, 0] *= noise

            model = self.reactive_power_model
            if model is not None:
                # q + sensitivity * (p / p_ref - 1), written in place to save memory
                q_profiles = load_profiles[:, :, 1]
                np.multiply(ref_curve, noise, out=q_profiles)
                del noise
                q_profiles -= 1
                q_profiles *= model.sensitivity(p_mw_array, q_mvar_array)[:, np.newaxis]
                q_profiles += q_mvar_array[:, np.newaxis]
                noise = np.random.standard_normal(size=profile_shape)
                noise *= model.noise_std * np.abs(p_mw_array)[:, np.newaxis]
                q_profiles += noise
            elif self.change_reactive_power:
                del noise
                np.multiply(
                    q_mvar_array[:, np.newaxis],
                    ref_curve,
                    out=load_profiles[:, :, 1],
                )
                noise = np.random.uniform(
                    1 - self.sigma,
                    1 + self.sigma,
                    size=profile_shape,
                )  # Add uniform noise
                load_profiles[:, :, 1] *= noise
            else:
                load_profiles[:, :, 1] = q_mvar_array[:, np.newaxis]
                print("No change in reactive power across scenarios")

        return load_profiles


class Powergraph(LoadScenarioGeneratorBase):
    r"""
    Load scenario generator using the PowerGraph method.

    Generates load scenarios by scaling the nominal active power profile
    with a normalized reference curve while keeping reactive power fixed.

    **Mathematical Model**

    Let:

    - $n$: Number of loads (indexed by $i \in \{1, \dots, n\}$)
    - $K$: Number of scenarios (indexed by $k \in \{1, \dots, K\}$)
    - $(p, q) \in (\mathbb{R}_{\geq 0}^n)^2$: Nominal active and reactive load vectors
    - $\text{ref}^k \in [0, 1]$: Normalized aggregate reference profile at scenario $k$
    - $(\tilde{p}_i^k, \tilde{q}_i^k) \in \mathbb{R}_{\geq 0}^2$: Active/reactive load at bus $i$ in scenario $k$

    The reference profile is computed by normalizing an aggregated profile:

    $$
    \text{ref}^k = \frac{\text{agg}^k}{\max_k \text{agg}^k}
    $$

    Then, for each bus $i$ and scenario $k$:

    $$
    \tilde{p}_i^k = p_i \cdot \text{ref}^k
    $$

    and reactive power is kept constant:

    $$
    \tilde{q}_i^k = q_i
    $$"""

    def __init__(
        self,
        agg_load_name: str,
    ):
        """Initializes the powergraph load scenario generator.

        Args:
            agg_load_name: Name of the aggregated load profile file.
        """
        self.agg_load_name = agg_load_name

    def __call__(
        self,
        net: Network,
        n_scenarios: int,
        scenario_log: str,
        max_iter: int,
        seed: int,
        *,
        coinhsl: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Generates load profiles based on aggregated load data.

        Args:
            net: The power network.
            n_scenarios: Number of scenarios to generate.
            scenario_log: Path to log file for scenario generation details.
            max_iter: Maximum iterations for the OPF solver (unused for Powergraph).
            seed: Global random seed for reproducibility.
            coinhsl: Accepted for interface compatibility; unused for Powergraph.
        Returns:
            numpy.ndarray: Array of shape (n_loads, n_scenarios, 2) containing p_mw and q_mvar values.
        """
        agg_load_path = resources.files("gridfm_datakit.load_profiles").joinpath(
            f"{self.agg_load_name}.csv",
        )
        agg_load = pd.read_csv(agg_load_path).to_numpy()
        agg_load = agg_load.reshape(agg_load.shape[0])
        ref_curve = agg_load / agg_load.max()
        print("u={}, l={}".format(ref_curve.max(), ref_curve.min()))

        p_mw_array = net.Pd.copy()
        q_mvar_array = net.Qd.copy()

        # if the number of requested scenarios is smaller than the number of timesteps in the load profile, we cut the load profile
        if n_scenarios <= ref_curve.shape[0]:
            print(
                "cutting the load profile (original length: {}, requested length: {})".format(
                    ref_curve.shape[0],
                    n_scenarios,
                ),
            )
            ref_curve = ref_curve[:n_scenarios]
        # if it is larger, we interpolate it
        else:
            print(
                "interpolating the load profile (original length: {}, requested length: {})".format(
                    ref_curve.shape[0],
                    n_scenarios,
                ),
            )
            ref_curve = self.interpolate_row(ref_curve, data_points=n_scenarios)

        load_profiles = np.empty(
            (p_mw_array.size, ref_curve.size, 2),
            dtype=np.float64,
        )
        np.multiply(
            p_mw_array[:, np.newaxis],
            ref_curve,
            out=load_profiles[:, :, 0],
        )
        load_profiles[:, :, 1] = q_mvar_array[:, np.newaxis]
        print("No change in reactive power across scenarios")

        return load_profiles


if __name__ == "__main__":
    """
    Demonstration of LoadScenariosFromAggProfile with specified parameters
    """
    from gridfm_datakit.network import load_net_from_pglib

    print("=== LoadScenariosFromAggProfile Demo ===")

    # Load a network
    print("Loading network...")
    network = load_net_from_pglib("case24_ieee_rts")
    print(
        f"Loaded network with {network.buses.shape[0]} buses, {network.gens.shape[0]} generators, {network.branches.shape[0]} branches",
    )

    # Count loads in the network
    load_count = np.sum(
        (network.buses[:, 2] > 0) | (network.buses[:, 3] > 0),
    )  # PD or QD > 0
    print(f"Network has {load_count} buses with loads")

    # Create load scenario generator with specified parameters
    print("\nCreating LoadScenariosFromAggProfile with specified parameters:")
    print("  - agg_load_name: 'default'")
    print("  - sigma: 0.2")
    print("  - change_reactive_power: True")
    print("  - global_range: 0.4")
    print("  - max_scaling_factor: 2.0")
    print("  - step_size: 0.025")
    print("  - start_scaling_factor: 0.8")

    load_generator = LoadScenariosFromAggProfile(
        agg_load_name="default",
        sigma=0.2,
        change_reactive_power=True,
        global_range=0.4,
        max_scaling_factor=2.0,
        step_size=0.025,
        start_scaling_factor=0.6,
    )

    print("\nLoad scenario generator created successfully!")
    print("Parameters stored:")
    print(f"  - agg_load_name: {load_generator.agg_load_name}")
    print(f"  - sigma: {load_generator.sigma}")
    print(f"  - change_reactive_power: {load_generator.change_reactive_power}")
    print(f"  - global_range: {load_generator.global_range}")
    print(f"  - max_scaling_factor: {load_generator.max_scaling_factor}")
    print(f"  - step_size: {load_generator.step_size}")
    print(f"  - start_scaling_factor: {load_generator.start_scaling_factor}")

    print("\nAttempting to generate load scenarios...")

    scenarios = load_generator(
        network,
        n_scenarios=5,
        scenarios_log="test_scenarios.log",
    )
    print(f"Successfully generated scenarios with shape: {scenarios.shape}")
