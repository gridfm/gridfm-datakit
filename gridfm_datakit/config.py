"""Validation models for gridfm-datakit configuration."""

from dataclasses import dataclass
from enum import Enum
from math import isclose
from pathlib import Path
from typing import Annotated, Any, Dict, Literal, Mapping, Optional, Protocol, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from gridfm_datakit.utils.random_seed import _DEFAULT_SEED_POLICY, _SeedPolicy


_PositiveInt = Annotated[int, Field(gt=0)]
_PositiveFloat = Annotated[float, Field(gt=0)]
_NonNegativeFloat = Annotated[float, Field(ge=0)]
_Probability = Annotated[float, Field(ge=0, le=1)]
_NonEmptyString = Annotated[str, Field(min_length=1)]
_TopologyElement = Literal["branch", "gen"]
_Seed = Annotated[
    int,
    Field(ge=_DEFAULT_SEED_POLICY.min_seed, le=_DEFAULT_SEED_POLICY.max_seed),
]


class _ConfigModel(BaseModel):
    """Base model shared by strict configuration schemas."""

    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        strict=True,
    )


class _NetworkConfig(_ConfigModel):
    """Static network input configuration."""

    name: _NonEmptyString
    source: Literal["pglib", "file"]
    network_dir: Optional[_NonEmptyString] = None
    file: Optional[_NonEmptyString] = None
    reader: Literal["native", "powsybl"] = "native"

    @model_validator(mode="after")
    def validate_file_location(self) -> "_NetworkConfig":
        """Require a usable location when loading a network from a file."""
        if self.source != "file":
            return self
        if self.reader == "native" and self.network_dir is None:
            raise ValueError(
                "network_dir is required when source='file' and reader='native'",
            )
        if self.reader == "powsybl" and self.file is None and self.network_dir is None:
            raise ValueError(
                "file or network_dir is required when source='file' and "
                "reader='powsybl'",
            )
        return self


class _LoadConfig(_ConfigModel):
    """Fields shared by static load scenario generators."""

    agg_profile: _NonEmptyString
    scenarios: _PositiveInt


class _AggregatedProfileLoadConfig(_LoadConfig):
    """Configuration for aggregated-profile load scenarios."""

    generator: Literal["agg_load_profile"]
    sigma: _NonNegativeFloat
    change_reactive_power: bool
    global_range: Annotated[float, Field(ge=0, le=1)]
    max_scaling_factor: _PositiveFloat
    step_size: _PositiveFloat
    start_scaling_factor: _PositiveFloat

    @model_validator(mode="after")
    def validate_scaling_bounds(self) -> "_AggregatedProfileLoadConfig":
        """Require the scaling search to start within its configured range."""
        if self.start_scaling_factor > self.max_scaling_factor:
            raise ValueError(
                "start_scaling_factor must be less than or equal to max_scaling_factor",
            )
        return self


class _PowergraphLoadConfig(_LoadConfig):
    """Configuration for PowerGraph load scenarios."""

    generator: Literal["powergraph"]
    sigma: Optional[_NonNegativeFloat] = None
    change_reactive_power: Optional[bool] = None
    global_range: Optional[Annotated[float, Field(ge=0, le=1)]] = None
    max_scaling_factor: Optional[_PositiveFloat] = None
    step_size: Optional[_PositiveFloat] = None
    start_scaling_factor: Optional[_PositiveFloat] = None


_StaticLoadConfig = Annotated[
    Union[_AggregatedProfileLoadConfig, _PowergraphLoadConfig],
    Field(discriminator="generator"),
]


class _TopologyConfig(_ConfigModel):
    """Optional fields shared by static topology perturbations."""

    k: Optional[_PositiveInt] = None
    n_topology_variants: Optional[_PositiveInt] = None
    elements: Optional[Annotated[list[_TopologyElement], Field(min_length=1)]] = None
    outage_count_probabilities: Optional[list[_Probability]] = None


class _RandomTopologyConfig(_TopologyConfig):
    """Configuration for random topology perturbations."""

    type: Literal["random"]
    k: _PositiveInt
    n_topology_variants: _PositiveInt

    @model_validator(mode="after")
    def validate_outage_count_probabilities(self) -> "_RandomTopologyConfig":
        """Validate the optional probability assigned to each outage count."""
        probabilities = self.outage_count_probabilities
        if probabilities is None:
            return self
        if len(probabilities) != self.k + 1:
            raise ValueError(
                "outage_count_probabilities must have length k + 1",
            )
        if not isclose(sum(probabilities), 1.0, abs_tol=1e-8):
            raise ValueError(
                "outage_count_probabilities must sum to 1.0",
            )
        return self


class _NMinusKTopologyConfig(_TopologyConfig):
    """Configuration for exhaustive N-k topology perturbations."""

    type: Literal["n_minus_k"]
    k: _PositiveInt


class _NoTopologyPerturbationConfig(_TopologyConfig):
    """Configuration that disables topology perturbations."""

    type: Literal["none"]


_StaticTopologyConfig = Annotated[
    Union[
        _RandomTopologyConfig,
        _NMinusKTopologyConfig,
        _NoTopologyPerturbationConfig,
    ],
    Field(discriminator="type"),
]


class _GenerationPerturbationConfig(_ConfigModel):
    """Fields shared by generator cost perturbations."""

    sigma: Optional[_NonNegativeFloat] = None


class _CostPermutationConfig(_GenerationPerturbationConfig):
    """Configuration for generator cost permutation."""

    type: Literal["cost_permutation"]


class _CostPerturbationConfig(_GenerationPerturbationConfig):
    """Configuration for generator cost scaling."""

    type: Literal["cost_perturbation"]
    sigma: _NonNegativeFloat


class _NoGenerationPerturbationConfig(_GenerationPerturbationConfig):
    """Configuration that disables generator perturbations."""

    type: Literal["none"]


_StaticGenerationPerturbationConfig = Annotated[
    Union[
        _CostPermutationConfig,
        _CostPerturbationConfig,
        _NoGenerationPerturbationConfig,
    ],
    Field(discriminator="type"),
]


class _AdmittancePerturbationConfig(_ConfigModel):
    """Fields shared by branch admittance perturbations."""

    sigma: Optional[_NonNegativeFloat] = None


class _RandomAdmittancePerturbationConfig(_AdmittancePerturbationConfig):
    """Configuration for random branch admittance perturbations."""

    type: Literal["random_perturbation"]
    sigma: _NonNegativeFloat


class _NoAdmittancePerturbationConfig(_AdmittancePerturbationConfig):
    """Configuration that disables admittance perturbations."""

    type: Literal["none"]


_StaticAdmittancePerturbationConfig = Annotated[
    Union[
        _RandomAdmittancePerturbationConfig,
        _NoAdmittancePerturbationConfig,
    ],
    Field(discriminator="type"),
]


class _ShuntBankConfig(_ConfigModel):
    """Discrete steps of one switchable shunt bank."""

    bus: int
    bs_steps_mvar: Annotated[list[float], Field(min_length=1)]
    gs_steps_mw: Optional[Annotated[list[float], Field(min_length=1)]] = None

    @model_validator(mode="after")
    def validate_step_counts(self) -> "_ShuntBankConfig":
        """Require one GS value per BS step when GS steps are given."""
        if self.gs_steps_mw is not None and len(self.gs_steps_mw) != len(
            self.bs_steps_mvar,
        ):
            raise ValueError(
                "gs_steps_mw must have as many steps as bs_steps_mvar",
            )
        return self


class _ShuntPerturbationConfig(_ConfigModel):
    """Optional fields shared by shunt perturbations."""

    sampling: Optional[Literal["uniform", "listed"]] = None
    shunts: Optional[Annotated[list[_ShuntBankConfig], Field(min_length=1)]] = None
    configurations: Optional[
        Annotated[list[list[Annotated[int, Field(ge=0)]]], Field(min_length=1)]
    ] = None


class _DiscreteShuntStepsConfig(_ShuntPerturbationConfig):
    """Configuration for discrete shunt step perturbations."""

    type: Literal["discrete_steps"]
    sampling: Literal["uniform", "listed"]
    shunts: Annotated[list[_ShuntBankConfig], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_sampling(self) -> "_DiscreteShuntStepsConfig":
        """Check the sampling arguments and the listed configurations."""
        buses = [shunt.bus for shunt in self.shunts]
        if len(set(buses)) != len(buses):
            raise ValueError("every shunt bus must be listed only once")
        if self.sampling == "uniform":
            if self.configurations is not None:
                raise ValueError("configurations is only used with listed sampling")
            return self
        if self.configurations is None:
            raise ValueError("configurations is required with listed sampling")
        for configuration in self.configurations:
            if len(configuration) != len(self.shunts):
                raise ValueError(
                    "every configuration must give one step index per shunt bank",
                )
            for step, shunt in zip(configuration, self.shunts):
                if step >= len(shunt.bs_steps_mvar):
                    raise ValueError(
                        f"step index {step} out of range for shunt bus {shunt.bus}",
                    )
        return self


class _NoShuntPerturbationConfig(_ShuntPerturbationConfig):
    """Configuration that disables shunt perturbations."""

    type: Literal["none"]


_StaticShuntPerturbationConfig = Annotated[
    Union[
        _DiscreteShuntStepsConfig,
        _NoShuntPerturbationConfig,
    ],
    Field(discriminator="type"),
]


class CoinHSLConfig(_ConfigModel):
    """Optional CoinHSL linear solver configuration for Ipopt.

    Attributes:
        enabled: Whether to use CoinHSL instead of Ipopt's default solver.
        linear_solver: Name of the CoinHSL linear solver.
        hsllib: Shared-library path, resolved from the working directory.
    """

    enabled: bool = False
    linear_solver: Literal["ma27", "ma57", "ma77", "ma86", "ma97"] = "ma57"
    hsllib: str = ""

    @model_validator(mode="after")
    def validate_library(self) -> "CoinHSLConfig":
        """Check enabled libraries before generation can overwrite output.

        Returns:
            Configuration with an absolute library path when enabled.

        Raises:
            ValueError: If an enabled library path is missing or is not a file.
        """
        if self.enabled:
            if not self.hsllib:
                raise ValueError("hsllib is required when CoinHSL is enabled")
            library = Path(self.hsllib).resolve()
            if not library.is_file():
                raise ValueError(f"CoinHSL library not found at: {library}")
            self.hsllib = str(library)
        return self


class _StaticSettingsConfig(_ConfigModel):
    """Settings required by static PF and OPF generation."""

    num_processes: _PositiveInt = 1
    process_backend: Literal["process_pool_executor", "multiprocessing_pool"] = (
        "process_pool_executor"
    )
    enable_checkpointing: bool = False
    scenario_timeout_sec: Optional[_PositiveFloat] = None
    data_dir: _NonEmptyString
    large_chunk_size: _PositiveInt = 1_000
    overwrite: bool
    mode: Literal["pf", "opf"]
    include_dc_res: bool
    enable_solver_logs: bool
    pf_fast: bool
    dcpf_fast: bool
    max_iter: _PositiveInt
    seed: Optional[_Seed] = None
    pf_solver: Literal["powermodel", "powsybl", "lightsim2grid"] = "powermodel"
    opf_formulation: Literal["polar", "rectangular"] = "polar"
    coinhsl: CoinHSLConfig = Field(default_factory=CoinHSLConfig)

    @model_validator(mode="after")
    def validate_timeout_backend(self) -> "_StaticSettingsConfig":
        """Timeouts need multiprocessing_pool, because those workers can be killed.

        Returns:
            Settings with a compatible process backend.

        Raises:
            ValueError: If a timeout is requested for the executor backend.
        """
        if (
            self.scenario_timeout_sec is not None
            and self.process_backend != "multiprocessing_pool"
        ):
            raise ValueError(
                "scenario_timeout_sec requires process_backend: multiprocessing_pool",
            )
        return self


class _StaticGenerationConfig(_ConfigModel):
    """Complete configuration for static PF or OPF generation."""

    network: _NetworkConfig
    load: _StaticLoadConfig
    topology_perturbation: _StaticTopologyConfig
    generation_perturbation: _StaticGenerationPerturbationConfig
    admittance_perturbation: _StaticAdmittancePerturbationConfig
    shunt_perturbation: Optional[_StaticShuntPerturbationConfig] = None
    settings: _StaticSettingsConfig


class _DynamicInputFilesConfig(_ConfigModel):
    """Input tables used to construct a dynamic simulation."""

    static_element_dynamic_models_file: _NonEmptyString
    automation_systems_file: _NonEmptyString
    events_file: Optional[_NonEmptyString] = None
    variables_file: _NonEmptyString


class _DynawoSolverParametersConfig(_ConfigModel):
    """Parameters accepted by the Dynawo simulation provider."""

    start_time: float
    stop_time: float
    parameters_file: Optional[_NonEmptyString] = None
    network_parameters_file: Optional[_NonEmptyString] = None
    network_parameters_id: Optional[_NonEmptyString] = None
    solver_type: Optional[Literal["SIM", "IDA", "none"]] = None
    solver_parameters_file: Optional[_NonEmptyString] = None
    solver_parameters_id: Optional[_NonEmptyString] = None
    precision: Optional[Union[_PositiveFloat, Literal["none"]]] = None

    @model_validator(mode="after")
    def validate_simulation_window(self) -> "_DynawoSolverParametersConfig":
        """Require a non-empty, forward-moving simulation window."""
        if self.stop_time <= self.start_time:
            raise ValueError("stop_time must be greater than start_time")
        return self


class _DynamicLoadflowParametersConfig(_ConfigModel):
    """Optional OpenLoadFlow overrides for the balanced initial state."""

    distributed_slack: Optional[bool] = None
    read_slack_bus: Optional[bool] = None
    write_slack_bus: Optional[bool] = None
    provider_parameters: Optional[Dict[str, Union[str, int, float, bool]]] = None


class _DynamicLoggingConfig(_ConfigModel):
    """Progress and per-simulation report settings."""

    verbosity: Literal["silent", "error", "warning", "info", "debug"] = "info"
    save_reports: bool = True


class _DynamicConfig(_ConfigModel):
    """Configuration owned by a dynamic simulation backend."""

    dynamic_solver: Literal["dynawo"]
    input_files: _DynamicInputFilesConfig
    solver_parameters: _DynawoSolverParametersConfig
    event_perturbation: Optional[Dict[str, Any]] = None
    loadflow_parameters: Optional[_DynamicLoadflowParametersConfig] = None
    run_validation: bool = Field(default=False, alias="validate")
    logging: _DynamicLoggingConfig = Field(default_factory=_DynamicLoggingConfig)

    @model_validator(mode="before")
    @classmethod
    def reject_removed_output_dir(cls, value: Any) -> Any:
        """Give users of the former second output root a migration message."""
        if isinstance(value, Mapping) and "output_dir" in value:
            raise ValueError(
                "dynamic.output_dir has been removed: dynamic outputs are now "
                "written under settings.data_dir, in "
                "{data_dir}/{network.name}/raw/dynamic/. Delete 'output_dir' "
                "from the dynamic block and set settings.data_dir instead.",
            )
        return value

    @model_validator(mode="after")
    def validate_event_perturbation_and_events_file(self) -> "_DynamicConfig":
        """Validate ``dynamic.event_perturbation`` and require ``events_file`` in file mode."""
        from gridfm_datakit.dynamic.event_perturbation import parse_event_perturbation

        parsed = parse_event_perturbation(
            self.event_perturbation,
            self.solver_parameters.start_time,
            self.solver_parameters.stop_time,
        )
        if parsed.type == "file" and self.input_files.events_file is None:
            raise ValueError(
                "dynamic.input_files.events_file is required when "
                "dynamic.event_perturbation.type is 'file'",
            )
        return self


class _DynamicSettingsConfig(_ConfigModel):
    """Execution settings used by dynamic generation."""

    num_processes: _PositiveInt = 1
    data_dir: _NonEmptyString
    large_chunk_size: _PositiveInt = 1_000
    overwrite: bool = False
    mode: Literal["pf"] = "pf"
    include_dc_res: Literal[False] = False
    enable_solver_logs: bool = False
    pf_fast: Literal[False] = False
    dcpf_fast: Literal[False] = False
    max_iter: _PositiveInt = 200
    seed: Optional[_Seed] = None
    pf_solver: Literal["powsybl"] = "powsybl"
    opf_formulation: Literal["polar"] = "polar"
    sn_mva: _PositiveFloat = 100.0
    coinhsl: CoinHSLConfig = Field(default_factory=CoinHSLConfig)


class _DynamicGenerationConfig(_ConfigModel):
    """Complete configuration for dynamic data generation."""

    network: _NetworkConfig
    load: _StaticLoadConfig
    topology_perturbation: _StaticTopologyConfig = Field(
        default_factory=lambda: _NoTopologyPerturbationConfig(type="none"),
    )
    generation_perturbation: _StaticGenerationPerturbationConfig = Field(
        default_factory=lambda: _NoGenerationPerturbationConfig(type="none"),
    )
    admittance_perturbation: _StaticAdmittancePerturbationConfig = Field(
        default_factory=lambda: _NoAdmittancePerturbationConfig(type="none"),
    )
    shunt_perturbation: Optional[_NoShuntPerturbationConfig] = None
    dynamic: _DynamicConfig
    settings: _DynamicSettingsConfig


@dataclass(frozen=True)
class _ConfigIssue:
    """Describe one semantic configuration error."""

    location: str
    message: str


class _ConfigRule(Protocol):
    """Interface implemented by cross-field configuration rules."""

    def check(self, config: Any) -> tuple[_ConfigIssue, ...]:
        """Return every issue found by this rule."""
        ...


class _NetworkCapability(Enum):
    """Network representations that readers can provide to solver backends."""

    GRIDFM_NETWORK = "GridFM network"
    POWSYBL_NETWORK = "PowSyBl network"
    POWSYBL_INDEX_MAPPING = "PowSyBl-to-GridFM index mapping"


_READER_CAPABILITIES = {
    "native": frozenset({_NetworkCapability.GRIDFM_NETWORK}),
    "powsybl": frozenset(
        {
            _NetworkCapability.GRIDFM_NETWORK,
            _NetworkCapability.POWSYBL_NETWORK,
            _NetworkCapability.POWSYBL_INDEX_MAPPING,
        },
    ),
}

_PF_SOLVER_REQUIREMENTS = {
    "powermodel": frozenset({_NetworkCapability.GRIDFM_NETWORK}),
    "powsybl": frozenset(
        {
            _NetworkCapability.POWSYBL_NETWORK,
            _NetworkCapability.POWSYBL_INDEX_MAPPING,
        },
    ),
    # lightsim2grid is built from the GridFM bus, generator, and branch arrays.
    "lightsim2grid": frozenset({_NetworkCapability.GRIDFM_NETWORK}),
}

_DYNAMIC_SOLVER_REQUIREMENTS = {
    "dynawo": frozenset(
        {
            _NetworkCapability.POWSYBL_NETWORK,
            _NetworkCapability.POWSYBL_INDEX_MAPPING,
        },
    ),
}


class _PfBackendCapabilityRule:
    """Require the selected reader to provide the PF backend's inputs."""

    def check(self, config: _StaticGenerationConfig) -> tuple[_ConfigIssue, ...]:
        """Report capabilities missing from a PF reader/solver combination."""
        if config.settings.mode != "pf":
            return ()

        provided = _READER_CAPABILITIES[config.network.reader]
        required = _PF_SOLVER_REQUIREMENTS[config.settings.pf_solver]
        missing = required - provided
        if not missing:
            return ()

        missing_names = ", ".join(sorted(capability.value for capability in missing))
        return (
            _ConfigIssue(
                location="configuration",
                message=(
                    f"settings.pf_solver={config.settings.pf_solver!r} is "
                    f"incompatible with network.reader={config.network.reader!r} "
                    f"in PF mode; missing capabilities: {missing_names}"
                ),
            ),
        )


class _DynamicBackendCapabilityRule:
    """Require the reader to provide the dynamic backend's network inputs."""

    def check(self, config: _DynamicGenerationConfig) -> tuple[_ConfigIssue, ...]:
        """Report capabilities missing from a reader/backend combination."""
        provided = _READER_CAPABILITIES[config.network.reader]
        required = _DYNAMIC_SOLVER_REQUIREMENTS[config.dynamic.dynamic_solver]
        missing = required - provided
        if not missing:
            return ()

        missing_names = ", ".join(sorted(capability.value for capability in missing))
        return (
            _ConfigIssue(
                location="configuration",
                message=(
                    f"dynamic.dynamic_solver={config.dynamic.dynamic_solver!r} is "
                    f"incompatible with network.reader={config.network.reader!r}; "
                    f"missing capabilities: {missing_names}"
                ),
            ),
        )


class _ShuntSolverRule:
    """Reject shunt perturbations with a PF solver that would ignore them."""

    def check(self, config: _StaticGenerationConfig) -> tuple[_ConfigIssue, ...]:
        """Report a shunt perturbation solved by PowSyBl in PF mode."""
        shunt = config.shunt_perturbation
        if (
            shunt is None
            or shunt.type == "none"
            or config.settings.mode != "pf"
            or config.settings.pf_solver != "powsybl"
        ):
            return ()
        return (
            _ConfigIssue(
                location="configuration",
                message=(
                    "shunt_perturbation is not supported with "
                    "settings.pf_solver='powsybl': the PowSyBl network is not "
                    "updated with the perturbed shunts; use powermodel or "
                    "lightsim2grid"
                ),
            ),
        )


@dataclass(frozen=True)
class _DerivedSeedRule:
    """Keep every possible distributed seed in NumPy's supported range."""

    policy: _SeedPolicy = _DEFAULT_SEED_POLICY

    def check(
        self,
        config: Union[_StaticGenerationConfig, _DynamicGenerationConfig],
    ) -> tuple[_ConfigIssue, ...]:
        """Report an overflow in the largest derived chunk seed."""
        max_derived_seed = self.policy.maximum_distributed_seed(
            config.settings.seed,
            config.load.scenarios,
        )
        if max_derived_seed <= self.policy.max_seed:
            return ()
        return (
            _ConfigIssue(
                location="configuration",
                message=(
                    "settings.seed and load.scenarios produce a derived random "
                    f"seed of {max_derived_seed}, exceeding NumPy's maximum seed "
                    f"{self.policy.max_seed}"
                ),
            ),
        )


_STATIC_CONFIG_RULES: tuple[_ConfigRule, ...] = (
    _PfBackendCapabilityRule(),
    _ShuntSolverRule(),
    _DerivedSeedRule(),
)

_DYNAMIC_CONFIG_RULES: tuple[_ConfigRule, ...] = (
    _DynamicBackendCapabilityRule(),
    _DerivedSeedRule(),
)


def _check_config_rules(
    config: Any,
    rules: tuple[_ConfigRule, ...],
) -> tuple[_ConfigIssue, ...]:
    """Run registered semantic rules for a parsed configuration."""
    return tuple(issue for rule in rules for issue in rule.check(config))


_DISCRIMINATOR_VALUES = {
    "agg_load_profile",
    "powergraph",
    "random",
    "n_minus_k",
    "none",
    "cost_permutation",
    "cost_perturbation",
    "random_perturbation",
    "discrete_steps",
}


def _format_error_location(location: tuple[Union[str, int], ...]) -> str:
    """Convert a Pydantic error location to a user-facing config path."""
    parts = [str(part) for part in location if part not in _DISCRIMINATOR_VALUES]
    return ".".join(parts) if parts else "configuration"


def _format_validation_errors(exc: ValidationError) -> list[str]:
    """Render Pydantic issues as user-facing configuration paths."""
    messages = []
    for error in exc.errors(include_url=False):
        location = _format_error_location(error["loc"])
        message = error["msg"].removeprefix("Value error, ")
        messages.append(f"- {location}: {message}")
    return messages


def validate_static_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a static PF or OPF configuration.

    Args:
        config: Parsed configuration mapping.

    Returns:
        Validated configuration with established defaults applied.

    Raises:
        ValueError: If required fields are missing, values have invalid types or
            ranges, or unknown fields are present.
    """
    try:
        validated = _StaticGenerationConfig.model_validate(config)
    except ValidationError as exc:
        messages = _format_validation_errors(exc)
        raise ValueError(
            "Invalid static configuration:\n" + "\n".join(messages),
        ) from exc

    issues = _check_config_rules(validated, _STATIC_CONFIG_RULES)
    if issues:
        messages = [f"- {issue.location}: {issue.message}" for issue in issues]
        raise ValueError(
            "Invalid static configuration:\n" + "\n".join(messages),
        )
    return validated.model_dump(exclude_none=True)


def validate_dynamic_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a dynamic generation configuration.

    Args:
        config: Parsed configuration mapping.

    Returns:
        Validated configuration with established defaults applied.

    Raises:
        ValueError: If required fields are missing, values have invalid types or
            ranges, unknown fields are present, or the selected reader cannot
            provide the dynamic backend's network representation.
    """
    try:
        validated = _DynamicGenerationConfig.model_validate(config)
    except ValidationError as exc:
        messages = _format_validation_errors(exc)
        raise ValueError(
            "Invalid dynamic configuration:\n" + "\n".join(messages),
        ) from exc

    issues = _check_config_rules(validated, _DYNAMIC_CONFIG_RULES)
    if issues:
        messages = [f"- {issue.location}: {issue.message}" for issue in issues]
        raise ValueError(
            "Invalid dynamic configuration:\n" + "\n".join(messages),
        )
    return validated.model_dump(exclude_none=True, by_alias=True)
