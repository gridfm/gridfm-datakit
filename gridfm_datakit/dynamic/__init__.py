"""
Dynamic simulation module for gridfm_datakit.

Provides a solver-agnostic layer for dynamic power system simulation data
generation. The first (and currently only) concrete backend is Dynaωo,
accessed through pypowsybl.dynamic.

Only the generic contracts (DynamicInputs, DynamicResults) and the
load_raw_inputs loader live here. Solver-specific logic is in submodules
(e.g. gridfm_datakit/dynamic/dynawo/).
"""

from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from gridfm_datakit.dynamic.event_perturbation import (
    EVENT_COLUMNS,
    EventPerturbation,
    parse_event_perturbation,
)
from gridfm_datakit.utils.param_handler import NestedNamespace, parse_parameter_string


# ---------------------------------------------------------------------------
# Column schemas for DynamicInputs DataFrames
# ---------------------------------------------------------------------------
# These are the minimum required columns validated by load_raw_inputs when
# dynamic_solver == "dynawo".

# WARNING: for the "static_id", please refer to the IDs given in the network file
# powsybl.network.get_xxx functions may return a slightly contaminated IDs (typically with "_")
# these IDs should not be used, which could lead to errors bulding up the dynamic model.

# The user can check the successful model build-up by reading report_node, included in the DynamicOutputs
# Advanced usage: it is possible to adjust report verbosity through simulation parameter "log.levelFilter"

# dynamic_models (divided into two dataframes static_element_dynamic_models and automation_systems )

STATIC_ELEMENT_DYNAMIC_MODELS_REQUIRED_COLS = {
    "category_name",  # str; category of the dynamic model
    "static_id",  # str; pypowsybl element ID to equip with a dynamic model
    "parameter_set_id",  # str; parameter set identifier (references a .par file group)
    "model_name",  # str; Dynawo model name  (e.g. "GeneratorSynchronousThreeWindings")
}

AUTOMATION_SYSTEMS_REQUIRED_COLS = {
    "category_name",  # str; category of the automation system
    "dynamic_model_id",  # str; identifier given to the automation system
    "parameter_set_id",  # str; parameter set identifier
    "params",  # str; parameters that vary according to category. Given as a single string with pattern: "<parameter1>=<value1>;<parameter2>=<value2>;..."
    "model_name",  # str; Dynawo model name (e.g. "UnderVoltage")
}

# events

EVENTS_REQUIRED_COLS = {
    "event_name",  # str; specificy the type of event, options = ['ActivePowerVariation', 'Disconnect', 'NodeFault', 'ReactivePowerVariation', 'ReferenceVoltageVariation']
    "static_id",  # str; pypowsybl element ID to which the event applies
    "start_time",  # str or float; event start time
    "params",  # str; parameters that vary according to event type. Given as a single string with pattern: "<parameter1>=<value1>;<parameter2>=<value2>;..."
}

# variables

VARIABLES_REQUIRED_COLS = {
    "type",  # str; either "Curve" for timeseries or "FinalStateValue" for the final state value only
    "model_id",  # str; identifier of the monitored element
    "variables",  # str; one variable per row; repeat model_id to monitor several (check the Dynawo dynamic model's description for the variables it exposes)
}

_STATIC_ELEMENT_DYNAMIC_MODELS_NON_EMPTY_COLS = {
    "category_name",
    "static_id",
    "parameter_set_id",
    "model_name",
}

_AUTOMATION_SYSTEMS_NON_EMPTY_COLS = {
    "category_name",
    "dynamic_model_id",
    "parameter_set_id",
    "model_name",
}

_EVENTS_NON_EMPTY_COLS = {
    "event_name",
    "static_id",
}

_VARIABLES_NON_EMPTY_COLS = {
    "type",
    "model_id",
    "variables",
}


# ---------------------------------------------------------------------------
# Generic data contracts
# ---------------------------------------------------------------------------


@dataclass
class DynamicInputs:
    """
    Solver-agnostic container for dynamic simulation inputs.

    All three attributes are pandas DataFrames or list of pandas DataFrames so they remain compatible with
    pypowsybl.dynamic's native input format and are easy to inspect or
    serialize for debugging.

    Attributes
    ----------
    dynamic_models : list[pd.DataFrame]
        List of 2 pandas DataFrames.
        First one is for the dynamic models that equip static elements:
            One row per network element to be equipped with a dynamic model.
            Required columns: category_name, static_id, parameter_set_id, model_name
            Note: unequipped static element will be given a default model
        Second one is for the automation systems:
            One row per automation system
            Required columns: category_name, dynamic_model_id, parameter_set_id, params, model_name
    events : pd.DataFrame
        One row per event in the simulation sequence.
        Required columns: event_name, static_id, start_time, params
        Empty unless dynamic.event_perturbation is of type file.
    variables : pd.DataFrame
        One row per monitored output variables (curve or final state value).
        Required columns: type, model_id, variables
    event_perturbation : EventPerturbation
        The parsed dynamic.event_perturbation block, type file when absent.
    """

    dynamic_models: list[pd.DataFrame]
    events: pd.DataFrame
    variables: pd.DataFrame
    event_perturbation: EventPerturbation = field(default_factory=EventPerturbation)


@dataclass
class DynamicResults:
    """
    Solver-agnostic container for dynamic simulation outputs.

    Attributes
    ----------
    dynamic_results : pandas.DataFrame
        Curves for one sample, indexed by time: shape **(n_timesteps, n_variables)**,
        one column per output variable. This is the solver's natural orientation
        and is kept as-is through the pipeline.

        Note the persistent store uses the *transposed* orientation: the writer in
        generate_dynamic transposes each sample to (n_variables, n_timesteps) and
        stacks them into a Zarr array of shape
        (n_scenarios, n_variables, n_timesteps).
    report : Any
        Dynamic simulation report including model build-up and problem resolution.
    final_state_values : Any, optional
        Values of the variables declared as "FinalStateValue" in the variables
        input table: one scalar per variable at the end of the simulation, rather
        than a trajectory. pypowsybl returns a DataFrame indexed by the flattened
        variable name with a single "values" column. None when the run monitors no
        such variable, in which case no final_state_values.parquet is written.
    """

    dynamic_results: Any  # pandas.DataFrame, (n_timesteps, n_variables)
    report: Any
    final_state_values: Any = None


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_raw_inputs(
    args: NestedNamespace,
) -> DynamicInputs:
    """Load dynamic simulation inputs from CSV files declared in the config.

    Reads the CSV (or Parquet) files listed under config.dynamic and
    returns a DynamicInputs instance. When dynamic_solver == "dynawo", the
    minimum required columns and non-empty string values for each DataFrame are
    validated.

    Parses ``args.dynamic.event_perturbation``. ``events_file`` is read only in
    ``file`` mode, the default; in ``none`` and ``random`` mode it is optional,
    ignored with a warning when set, and the events frame is empty.

    Args
    ----
    args : NestedNamespace
        Configuration object. ``args.dynamic.input_files`` must carry:
        - static_element_dynamic_models_file     : path to the models CSV
        - automation_systems_file                : path to the automation systems CSV
        - events_file                            : path to the events CSV,
                                                   file mode only
        - variables_file                         : path to the variables CSV
        and ``args.dynamic.dynamic_solver`` the solver name ("dynawo" or future
        alternatives); it defaults to "dynawo" when absent.

    Returns
    -------
    DynamicInputs

    Raises
    ------
    FileNotFoundError
        If any of the input files read is missing.
    ValueError
        If required columns or values are absent from a DataFrame, if a key
        column holds an unsupported value, if a parameter string violates its
        category's contract, if the variables table declares no "Curve" row
        (Dynawo solver only), or if dynamic.event_perturbation is malformed.
    TypeError
        If any of the input files is not of CSV or Parquet format.
    """
    dyn_input_cfg = args.dynamic.input_files

    dynamic_models = [
        _load_table(dyn_input_cfg.static_element_dynamic_models_file),
        _load_table(dyn_input_cfg.automation_systems_file),
    ]

    solver_parameters = getattr(args.dynamic, "solver_parameters", None)
    event_perturbation = parse_event_perturbation(
        getattr(args.dynamic, "event_perturbation", None),
        getattr(solver_parameters, "start_time", None),
        getattr(solver_parameters, "stop_time", None),
    )
    if event_perturbation.type == "file":
        events = _load_table(dyn_input_cfg.events_file)
    else:
        if getattr(dyn_input_cfg, "events_file", None) is not None:
            warnings.warn(
                f"dynamic.input_files.events_file is ignored with "
                f"dynamic.event_perturbation.type {event_perturbation.type!r}",
                stacklevel=2,
            )
        events = pd.DataFrame(columns=EVENT_COLUMNS)
    variables = _load_table(dyn_input_cfg.variables_file)

    solver = getattr(args.dynamic, "dynamic_solver", "dynawo")
    if solver == "dynawo":
        _check_cols(
            dynamic_models[0],
            STATIC_ELEMENT_DYNAMIC_MODELS_REQUIRED_COLS,
            "static_element_dynamic_models",
        )
        _check_cols(
            dynamic_models[1],
            AUTOMATION_SYSTEMS_REQUIRED_COLS,
            "automation_systems",
        )
        _check_cols(
            events,
            EVENTS_REQUIRED_COLS,
            "events",
        )
        _check_cols(
            variables,
            VARIABLES_REQUIRED_COLS,
            "variables",
        )
        dynamic_models = [_normalize_dtypes(df) for df in dynamic_models]
        events = _normalize_dtypes(events)
        variables = _normalize_dtypes(variables)
        _check_non_empty_values(
            dynamic_models[0],
            _STATIC_ELEMENT_DYNAMIC_MODELS_NON_EMPTY_COLS,
            "static_element_dynamic_models",
        )
        _check_non_empty_values(
            dynamic_models[1],
            _AUTOMATION_SYSTEMS_NON_EMPTY_COLS,
            "automation_systems",
        )
        _check_non_empty_values(
            events,
            _EVENTS_NON_EMPTY_COLS,
            "events",
        )
        _check_non_empty_values(
            variables,
            _VARIABLES_NON_EMPTY_COLS,
            "variables",
        )
        _validate_dynawo_values(dynamic_models[1], events, variables)

    return DynamicInputs(
        dynamic_models=dynamic_models,
        events=events,
        variables=variables,
        event_perturbation=event_perturbation,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


# Columns whose values are element/model IDs or names, and must be strings:
# a numeric-looking ID (e.g. a bus named "2") would otherwise be read as int and
# fail to match pypowsybl's string IDs. ``start_time`` is the only numeric field.
_STRING_COLS = {
    "category_name",
    "static_id",
    "parameter_set_id",
    "model_name",
    "dynamic_model_id",
    "params",
    "event_name",
    "type",
    "model_id",
    "variables",
}


def _normalize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce ID/name columns to str and ``start_time`` to float in place.

    Guards against numeric-looking IDs silently becoming ints (which then fail to
    match pypowsybl's string element IDs). Missing string values become "".
    """
    for col in df.columns:
        if col in _STRING_COLS:
            df[col] = df[col].astype("string").fillna("").astype(str)
        elif col == "start_time":
            df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    return df


def _check_non_empty_values(
    df: pd.DataFrame,
    columns: set[str],
    file_label: str,
) -> None:
    """Reject empty required string values in a normalized input table.

    Args:
        df: Normalized input table.
        columns: String columns whose values must not be empty.
        file_label: Input-table name used in diagnostics.

    Raises:
        ValueError: If a required value is empty or contains only whitespace.
    """
    empty_rows = {}
    for column in sorted(columns):
        empty_mask = df[column].str.strip().eq("")
        if empty_mask.any():
            empty_rows[column] = df.index[empty_mask].tolist()
    if not empty_rows:
        return

    details = ", ".join(
        f"{column} row(s) {rows}" for column, rows in empty_rows.items()
    )
    raise ValueError(
        f"{file_label}: required values must not be empty: {details}.",
    )


def _validate_dynawo_values(
    automation_systems: pd.DataFrame,
    events: pd.DataFrame,
    variables: pd.DataFrame,
) -> None:
    """Validate the *values* of the Dynawo input tables, not just their columns.

    Every value checked here is used later as a key into one of the mapping dicts
    in dynawo/utils.py (or as a branch in _map_variables_dynawo). Without this,
    a single typo surfaces either as a bare ``KeyError`` from deep inside a worker
    process (where it fails every chunk and the user only ever sees "every
    scenario failed"), or, worse, is silently ignored: an unrecognised variable
    ``type`` monitors nothing, so Dynawo returns SUCCESS with empty curves and the
    run only dies much later, in the Zarr writer, after all the compute.

    Raises
    ------
    ValueError
        Naming the offending value, its column, and the accepted values.
    """
    # Imported here rather than at module scope: these are Dynawo-specific and this
    # module is the solver-agnostic layer.
    from gridfm_datakit.dynamic.dynawo.utils import (
        AUTOMATION_SYSTEM_PARAMS_MAPPING,
        EVENT_PARAMS_MAPPING,
        UNSUPPORTED_CSV_AUTOMATION_SYSTEMS,
        VARIABLE_TYPES,
    )

    def _check_values(df, column, accepted, file_label):
        if column not in df.columns:  # already reported by _check_cols
            return
        unknown = sorted(set(df[column].unique()) - set(accepted))
        if unknown:
            raise ValueError(
                f"{file_label}: unsupported {column} {unknown}. "
                f"Accepted values: {sorted(accepted)}.",
            )

    _check_values(
        automation_systems,
        "category_name",
        AUTOMATION_SYSTEM_PARAMS_MAPPING,
        "automation_systems",
    )
    _check_values(events, "event_name", EVENT_PARAMS_MAPPING, "events")
    _check_values(variables, "type", VARIABLE_TYPES, "variables")

    unsupported_rows = automation_systems[
        automation_systems["category_name"].isin(
            UNSUPPORTED_CSV_AUTOMATION_SYSTEMS,
        )
    ]
    if not unsupported_rows.empty:
        categories = sorted(set(unsupported_rows["category_name"]))
        rows = list(unsupported_rows.index)
        raise ValueError(
            "automation_systems: categories "
            f"{categories} cannot be configured from the flat params column; "
            "they require DataFrame-valued parameters. "
            f"Offending rows: {rows}.",
        )

    _validate_parameter_rows(
        automation_systems,
        kind_column="category_name",
        parameter_mapping=AUTOMATION_SYSTEM_PARAMS_MAPPING,
        file_label="automation_systems",
    )
    _validate_parameter_rows(
        events,
        kind_column="event_name",
        parameter_mapping=EVENT_PARAMS_MAPPING,
        file_label="events",
    )

    # The dynamic time-series store is built from "Curve" rows only. With none, the
    # simulation runs, monitors nothing, and returns an empty curves frame, which
    # would otherwise blow up the Zarr writer with an opaque ZeroDivisionError.
    if "type" in variables.columns and "Curve" not in set(variables["type"]):
        raise ValueError(
            "variables: no row of type 'Curve'. The dynamic results store is built "
            "from Curve rows, so at least one is required.",
        )


def _validate_parameter_rows(
    df: pd.DataFrame,
    *,
    kind_column: str,
    parameter_mapping: dict[str, list[str]],
    file_label: str,
) -> None:
    """Validate the serialization and keys of each parameter string.

    This validates only what must be resolved before mapping: the local
    ``key=value`` syntax, duplicate keys, and keys that the adapter would
    otherwise silently discard. Whether required keys are present and whether
    their values are meaningful is delegated to pypowsybl/Dynawo.

    Args:
        df: Normalized input table.
        kind_column: Column selecting the parameter contract for a row.
        parameter_mapping: Recognized parameter names for each supported kind.
        file_label: Input-table name used in diagnostics.

    Raises:
        ValueError: If a parameter string is malformed, contains duplicate
            keys, or contains keys the adapter cannot forward.
    """
    for row_index, row in df.iterrows():
        kind = row[kind_column]
        try:
            parsed = parse_parameter_string(row["params"])
        except ValueError as exc:
            raise ValueError(
                f"{file_label} row {row_index!r} ({kind_column}={kind!r}): "
                f"invalid params: {exc}",
            ) from exc

        expected = set(parameter_mapping[kind])
        unexpected = sorted(set(parsed) - expected)
        if unexpected:
            raise ValueError(
                f"{file_label} row {row_index!r} ({kind_column}={kind!r}): "
                f"invalid params: unexpected parameter(s) {unexpected}",
            )


def _check_cols(df: pd.DataFrame, required: set[str], file_label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{file_label} is missing required columns: {sorted(missing)}. "
            f"Present columns: {list(df.columns)}",
        )


# Delimiters the CSV sniffer is allowed to choose between. Restricting the set is
# what makes sniffing safe: left unconstrained, csv.Sniffer picks any character
# that looks regular, so a single-column file yields a letter ("e") and parses to
# silent garbage. Covers the comma/semicolon convention split plus tabs.
_CSV_DELIMITERS = ",;\t"


def _read_csv_sample(p: Path) -> str:
    """Return whole lines from the head of a CSV, for delimiter sniffing."""
    sample = p.read_text(encoding="utf-8")[:8192]
    # Never end mid-line: a truncated last line can carry an unbalanced quote or a
    # partial field, either of which skews the sniffer.
    cut = sample.rfind("\n")
    return sample[: cut + 1] if cut != -1 else sample


def _load_table(path: str) -> pd.DataFrame:
    """Load a CSV or Parquet file into a DataFrame.

    CSV delimiters are sniffed rather than assumed, so the files work under both
    the North American (",") and European (";") conventions. The sniffer falls
    back to "," when it cannot decide, which is the case for a header-only or
    single-column file, where there is no delimiter to find.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dynamic input file not found: {path}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    elif p.suffix.lower() == ".csv":
        try:
            sep = (
                csv.Sniffer()
                .sniff(
                    _read_csv_sample(p),
                    delimiters=_CSV_DELIMITERS,
                )
                .delimiter
            )
        except csv.Error:
            sep = ","
        return pd.read_csv(p, sep=sep)
    else:
        raise TypeError(f"A csv or parquet file is expected, instead received {p}")


__all__ = [
    "DynamicInputs",
    "DynamicResults",
    "load_raw_inputs",
    "STATIC_ELEMENT_DYNAMIC_MODELS_REQUIRED_COLS",
    "AUTOMATION_SYSTEMS_REQUIRED_COLS",
    "EVENTS_REQUIRED_COLS",
    "VARIABLES_REQUIRED_COLS",
]
