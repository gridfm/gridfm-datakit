"""Main data generation module for gridfm_datakit."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import json
from multiprocessing.pool import Pool
from queue import Empty
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

import gridfm_datakit.lightsim2grid as lightsim2grid
import gridfm_datakit.powsybl as powsybl
from gridfm_datakit.config import CoinHSLConfig, validate_static_config
from gridfm_datakit.checkpoint import GenerationCheckpoint
from gridfm_datakit.process.scenario_timeout import ScenarioTimeout, ScenarioTimeoutPool
from gridfm_datakit.network import (
    Network,
    get_pglib_file_path,
    load_net_from_file,
    load_net_from_pglib,
)
from gridfm_datakit.perturbations.load_perturbation import (
    load_scenarios_to_df,
    plot_load_scenarios_combined,
    scenarios_df_to_array,
)
from gridfm_datakit.process.process_network import (
    _initialize_scenario_worker,
    _process_scenario_worker,
    init_julia,
    process_scenario_opf_mode,
    process_scenario_pf_mode,
)
from gridfm_datakit.save import (
    save_node_edge_data,
)
from gridfm_datakit.utils.param_handler import (
    NestedNamespace,
    get_load_scenario_generator,
    initialize_admittance_generator,
    initialize_generation_generator,
    initialize_shunt_generator,
    initialize_topology_generator,
)
from gridfm_datakit.utils.random_seed import _DEFAULT_SEED_POLICY, custom_seed
from gridfm_datakit.utils.utils import Tee, write_parquet, write_ram_usage_distributed


def _split_range(start: int, stop: int, n_parts: int) -> List[Tuple[int, int]]:
    """Split a range into balanced contiguous bounds without materializing indices."""
    length = stop - start
    if length < 0:
        raise ValueError("stop must be greater than or equal to start")
    if length == 0:
        return []
    if n_parts <= 0:
        raise ValueError("n_parts must be positive")

    n_parts = min(n_parts, length)
    quotient, remainder = divmod(length, n_parts)
    bounds = []
    cursor = start
    for part_index in range(n_parts):
        part_size = quotient + (part_index < remainder)
        bounds.append((cursor, cursor + part_size))
        cursor += part_size
    return bounds


def _collect_pool_results(
    pool: Pool,
    tasks: List[Tuple[int, np.ndarray]],
    progress_queue: Any,
    progress_bar: tqdm,
) -> Dict[int, Tuple]:
    """Collect pool results by chunk offset while displaying scenario progress.

    Args:
        pool: Spawned pool initialized with the run's worker state.
        tasks: Global offsets paired with contiguous scenario slices.
        progress_queue: Manager queue receiving completed-scenario counts.
        progress_bar: Parent-process progress display.

    Returns:
        Worker results keyed by their submitted global offsets.

    Raises:
        RuntimeError: If a task raises or a worker reports a chunk failure.
    """
    pending = {
        start: pool.apply_async(_process_scenario_worker, ((start, scenarios),))
        for start, scenarios in tasks
    }
    results = {}
    while pending:
        for start in list(pending):
            if not pending[start].ready():
                continue
            try:
                result = pending.pop(start).get()
            except Exception as error:
                raise RuntimeError(
                    f"Scenario worker failed for chunk starting at {start}",
                ) from error
            if result[2] is not None:
                raise RuntimeError(
                    f"Scenario chunk starting at {start} failed: {result[2]}\n{result[3]}",
                ) from result[2]
            results[start] = result
        try:
            progress_bar.update(progress_queue.get(timeout=0.1))
        except Empty:
            pass

    # Queue puts complete before a worker returns; drain final ticks before
    # the next large chunk so progress cannot be counted twice or leak across chunks.
    while True:
        try:
            progress_bar.update(progress_queue.get_nowait())
        except Empty:
            break
    return results


def _setup_environment(
    config: Union[str, Dict[str, Any], NestedNamespace],
    *,
    allow_checkpointing: bool = False,
) -> Tuple[NestedNamespace, str, Dict[str, str], int]:
    """Setup the environment for data generation.

    Args:
        config: Configuration can be provided in three ways:
            1. Path to a YAML config file (str)
            2. Configuration dictionary (Dict)
            3. NestedNamespace object (NestedNamespace)
        allow_checkpointing: Whether the calling pipeline supports chunk recovery.

    Returns:
        Tuple of (args, base_path, file_paths, seed)

    Raises:
        TypeError: If config is not a path, dictionary, or NestedNamespace.
        ValueError: If a static configuration is invalid.
    """
    if isinstance(config, str):
        with open(config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    elif isinstance(config, NestedNamespace):
        config = config.to_dict()
    elif not isinstance(config, dict):
        raise TypeError(
            "config must be a YAML path, a dictionary, or a NestedNamespace, "
            f"got {type(config).__name__}",
        )

    if not isinstance(config, dict):
        raise ValueError(
            f"Configuration must contain a YAML mapping, got {type(config).__name__}",
        )

    is_dynamic_config = bool(config.get("dynamic"))
    if not is_dynamic_config:
        config = validate_static_config(config)
    checkpointing = config.get("settings", {}).get("enable_checkpointing", False)
    if checkpointing and (is_dynamic_config or not allow_checkpointing):
        raise ValueError(
            "enable_checkpointing is supported only by static generate_power_flow_data_distributed",
        )
    if config.get("settings", {}).get("scenario_timeout_sec") is not None and (
        is_dynamic_config or not allow_checkpointing
    ):
        raise ValueError(
            "scenario_timeout_sec is supported only by static generate_power_flow_data_distributed",
        )
    base_path = os.path.join(
        config["settings"]["data_dir"],
        config["network"]["name"],
        "raw",
    )
    checkpoint = GenerationCheckpoint.load(Path(base_path), config)
    if checkpoint is not None:
        config["settings"]["seed"] = checkpoint.state.seed
        config = validate_static_config(config)
    args = NestedNamespace(**config)

    # Dynamic configs share setup but retain their own configuration validator.
    if is_dynamic_config:
        args.settings.coinhsl = NestedNamespace(
            **CoinHSLConfig.model_validate(
                config.get("settings", {}).get("coinhsl", {}),
            ).model_dump(),
        )

    # Set global seed if provided, otherwise generate a unique seed for this generation
    if (
        hasattr(args.settings, "seed")
        and args.settings.seed is not None
        and args.settings.seed != ""
    ):
        seed = args.settings.seed
        print(f"Global random seed set to: {seed}")

    else:
        # Generate a unique seed for non-reproducible but independent scenarios
        # This ensures scenarios are i.i.d. within a run, but different across runs
        seed = _DEFAULT_SEED_POLICY.random_base_seed()
        print(f"No seed provided. Using seed={seed}")

    if checkpointing:
        args.settings.seed = seed

    # Dynamic generation retains its dedicated validator for now. Static
    # configurations receive these defaults from the Pydantic schema above.
    if is_dynamic_config:
        reader = getattr(args.network, "reader", "native")
        if reader not in ("native", "powsybl"):
            raise ValueError(
                f"network.reader must be 'native' or 'powsybl', got {reader!r}",
            )
        args.network.reader = reader

        # pf_solver controls which engine solves the power flow in PF mode.
        # 'powsybl' requires network.reader 'powsybl'. OPF is always solved
        # by PowerModels, so this value is only stored in OPF mode.
        pf_solver = getattr(args.settings, "pf_solver", "powermodel")
        if pf_solver not in ("powermodel", "powsybl", "lightsim2grid"):
            raise ValueError(
                "settings.pf_solver must be 'powermodel', 'powsybl' or 'lightsim2grid', "
                f"got {pf_solver!r}",
            )
        args.settings.pf_solver = pf_solver

        opf_formulation = getattr(args.settings, "opf_formulation", "polar")
        if opf_formulation not in ("polar", "rectangular"):
            raise ValueError(
                "settings.opf_formulation must be 'polar' or 'rectangular', "
                f"got {opf_formulation!r}",
            )
        args.settings.opf_formulation = opf_formulation

    # Static configs are checked by the schema. This still has to run for both
    # paths: the schema cannot tell whether the package is installed, and the
    # check must happen before an existing output directory is removed.
    if args.settings.pf_solver == "lightsim2grid":
        lightsim2grid.check_lightsim2grid_available()

    # Setup output directory
    base_path = os.path.join(args.settings.data_dir, args.network.name, "raw")
    if os.path.exists(base_path) and args.settings.overwrite:
        shutil.rmtree(base_path)
    os.makedirs(base_path, exist_ok=True)

    # Setup solver logs directory under data_dir/solver_log
    solver_log_dir = (
        os.path.join(base_path, "solver_log")
        if args.settings.enable_solver_logs
        else None
    )
    os.makedirs(solver_log_dir, exist_ok=True) if solver_log_dir is not None else None

    # Setup file paths
    file_paths = {
        "tqdm_log": os.path.join(base_path, "tqdm.log"),
        "error_log": os.path.join(base_path, "error.log"),
        "args_log": os.path.join(base_path, "args.log"),
        "config": os.path.join(base_path, "config.yaml"),
        "solver_log_dir": solver_log_dir,
        "bus_data": os.path.join(base_path, "bus_data.parquet"),
        "branch_data": os.path.join(base_path, "branch_data.parquet"),
        "gen_data": os.path.join(base_path, "gen_data.parquet"),
        "y_bus_data": os.path.join(base_path, "y_bus_data.parquet"),
        "runtime_data": os.path.join(base_path, "runtime_data.parquet"),
        "scenarios": os.path.join(
            base_path,
            f"scenarios_{args.load.generator}.parquet",
        ),
        "scenarios_plot": os.path.join(
            base_path,
            f"scenarios_{args.load.generator}.html",
        ),
        "scenarios_log": os.path.join(
            base_path,
            f"scenarios_{args.load.generator}.log",
        ),
    }
    if checkpointing:
        file_paths["checkpoint"] = os.path.join(base_path, "checkpoint.json")
    if getattr(args.settings, "scenario_timeout_sec", None) is not None:
        file_paths["timeouts_log"] = os.path.join(
            base_path,
            "timed_out_scenarios.jsonl",
        )
        Path(file_paths["timeouts_log"]).touch(exist_ok=True)

    # Initialize logs
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for log_file in [
        file_paths["tqdm_log"],
        file_paths["error_log"],
        file_paths["scenarios_log"],
        file_paths["args_log"],
    ]:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"\nNew generation started at {timestamp}\n")
            if log_file == file_paths["args_log"]:
                yaml.safe_dump(args.to_dict(), f)

    with open(file_paths["config"], "w", encoding="utf-8") as f:
        yaml.safe_dump(args.to_dict(), f)

    return args, base_path, file_paths, seed


def _powsybl_network_path(args: NestedNamespace) -> str:
    """Return the network file the powsybl reader loads.

    Args:
        args: Configuration object, ``network.source`` ``pglib`` or ``file``.

    Returns:
        The PGLib file, downloaded and corrected if needed, or the given file.

    Raises:
        ValueError: If ``network.source`` is neither ``pglib`` nor ``file``.
    """
    if args.network.source == "pglib":
        return get_pglib_file_path(args.network.name)
    if args.network.source != "file":
        raise ValueError(
            f"network.source must be 'pglib' or 'file', got {args.network.source!r}",
        )
    if getattr(args.network, "file", None):
        return args.network.file
    return os.path.join(args.network.network_dir, args.network.name) + ".m"


def _prepare_network_and_scenarios(
    args: NestedNamespace,
    file_paths: Dict[str, str],
    seed: int,
    read_scenarios_from_file: bool = False,
) -> Tuple[Network, np.ndarray, Dict[str, Any]]:
    """Prepare the network and generate load scenarios.

    Args:
        args: Configuration object
        file_paths: Dictionary of file paths
        seed: Global random seed for reproducibility.
        read_scenarios_from_file: When true and the scenarios parquet already
            exists, load it instead of regenerating. Used to resume a partially
            completed checkpointed run without regenerating load scenarios.

    Returns:
        Tuple of (network, scenarios, meta)
    """
    meta = {}
    reader = args.network.reader  # already validated in _setup_environment

    if args.network.source == "pglib":
        if reader == "powsybl":
            network_path = _powsybl_network_path(args)
            loaded_net = powsybl.load_net(network_path)
            meta["pp_net"] = loaded_net.pp_net
            meta["network_path"] = network_path
            meta["mapping_p2g"] = loaded_net.mapping_p2g
            net = loaded_net.gfm_net
        else:
            net = load_net_from_pglib(args.network.name)
    elif args.network.source == "file":
        if reader == "powsybl":
            network_path = _powsybl_network_path(args)
            loaded_net = powsybl.load_net(network_path)
            meta["pp_net"] = loaded_net.pp_net
            meta["network_path"] = network_path
            meta["mapping_p2g"] = loaded_net.mapping_p2g
            net = loaded_net.gfm_net
        else:
            net = load_net_from_file(
                os.path.join(args.network.network_dir, args.network.name) + ".m",
            )
    else:
        raise ValueError(
            f"network.source must be 'pglib' or 'file', got {args.network.source!r}",
        )

    if read_scenarios_from_file and os.path.exists(file_paths["scenarios"]):
        # Resume a partially completed run: reuse the scenarios saved by the
        # interrupted run instead of regenerating (and re-solving) them.
        print(f"Reading existing load scenarios from {file_paths['scenarios']}")
        scenarios = scenarios_df_to_array(pd.read_parquet(file_paths["scenarios"]))
        if scenarios.shape[1] != args.load.scenarios:
            raise ValueError(
                "read_scenarios_from_file found "
                f"{scenarios.shape[1]} scenarios in {file_paths['scenarios']}, "
                f"but the configuration expects {args.load.scenarios}",
            )
    else:
        # Generate load scenarios
        load_scenario_generator = get_load_scenario_generator(args.load)
        scenarios = load_scenario_generator(
            net,
            args.load.scenarios,
            file_paths["scenarios_log"],
            max_iter=args.settings.max_iter,
            seed=seed,
            coinhsl=args.settings.coinhsl.to_dict(),
        )
        scenarios_df = load_scenarios_to_df(scenarios)
        write_parquet(scenarios_df, file_paths["scenarios"])
        if net.buses.shape[0] <= 100:
            plot_load_scenarios_combined(scenarios_df, file_paths["scenarios_plot"])
        else:
            print(
                "Skipping plot of scenarios for large networks (number of buses > 100)",
            )

    return net, scenarios, meta


def _save_generated_data(
    net: Network,
    processed_data: List,
    file_paths: Dict[str, str],
    base_path: str,
    args: NestedNamespace,
) -> None:
    """Save the generated data to files.

    Args:
        net: Network object
        processed_data: List of processed data arrays
        file_paths: Dictionary of file paths
        base_path: Base output directory
        args: Configuration object
    """
    if len(processed_data) > 0:
        save_node_edge_data(
            net,
            file_paths["bus_data"],
            file_paths["branch_data"],
            file_paths["gen_data"],
            file_paths["y_bus_data"],
            file_paths["runtime_data"],
            processed_data,
            include_dc_res=args.settings.include_dc_res,
        )


def generate_power_flow_data(
    config: Union[str, Dict[str, Any], NestedNamespace],
) -> Dict[str, str]:
    """Generate power flow data based on the provided configuration using sequential processing.

    Args:
        config: Configuration can be provided in three ways:
            1. Path to a YAML config file (str)
            2. Configuration dictionary (Dict)
            3. NestedNamespace object (NestedNamespace)
            The config must include settings, network, load, and perturbation configurations.

    Returns:
        Dictionary with paths to generated artifacts:
        {
            'tqdm_log': progress log file,
            'error_log': error log file,
            'args_log': configuration dump file,
            'config': run configuration (YAML),
            'bus_data': bus-level features CSV (BUS_COLUMNS),
            'branch_data': branch-level features CSV (BRANCH_COLUMNS),
            'gen_data': generator features CSV (GEN_COLUMNS),
            'y_bus_data': Y-bus nonzero entries CSV,
            'scenarios': load scenarios Parquet,
            'scenarios_plot': load scenarios plot HTML,
            'scenarios_log': load scenario generation log
        }

    Note:
        The function creates output files under {settings.data_dir}/{network.name}/raw/:

        - tqdm.log: Progress tracking
        - error.log: Error messages
        - args.log: Configuration parameters (YAML dump, appended per run)
        - config.yaml: Run configuration, rewritten each run
        - bus_data.parquet: Bus-level features for each scenario
        - branch_data.parquet: Branch-level features for each scenario
        - gen_data.parquet: Generator features for each scenario
        - y_bus_data.parquet: Nonzero Y-bus entries for each scenario
        - scenarios_{generator}.parquet: Load scenarios (per-element time series)
        - scenarios_{generator}.html: Load scenario plots
        - scenarios_{generator}.log: Load scenario generation notes
    """

    # Setup environment
    args, base_path, file_paths, seed = _setup_environment(config)

    # Prepare network and scenarios
    net, scenarios, meta = _prepare_network_and_scenarios(args, file_paths, seed)

    # Initialize topology generator
    topology_generator = initialize_topology_generator(args.topology_perturbation, net)

    # Initialize generation generator
    generation_generator = initialize_generation_generator(
        args.generation_perturbation,
        net,
    )

    # Initialize admittance generator
    admittance_generator = initialize_admittance_generator(
        args.admittance_perturbation,
        net,
    )

    # Initialize shunt generator (the section is optional)
    shunt_generator = initialize_shunt_generator(
        getattr(args, "shunt_perturbation", None),
        net,
    )

    jl = init_julia(
        args.settings.max_iter,
        file_paths["solver_log_dir"],
        opf_formulation=args.settings.opf_formulation,
        coinhsl=args.settings.coinhsl.to_dict(),
    )

    processed_data = []
    # Flush results to disk periodically so memory stays bounded, mirroring
    # the distributed path. Configs without large_chunk_size keep the old
    # save-once-at-the-end behavior.
    flush_every = getattr(args.settings, "large_chunk_size", None)

    # Process scenarios sequentially with deterministic seed
    # Use custom_seed to control randomness for reproducibility
    with custom_seed(_DEFAULT_SEED_POLICY.sequential_seed(seed)):
        with open(file_paths["tqdm_log"], "a", encoding="utf-8") as f:
            with tqdm(
                total=args.load.scenarios,
                desc="Processing scenarios",
                file=Tee(sys.stdout, f),
                miniters=5,
            ) as pbar:
                for scenario_index in range(args.load.scenarios):
                    # Process the scenario
                    if args.settings.mode == "opf":
                        processed_data = process_scenario_opf_mode(
                            net,
                            scenarios,
                            scenario_index,
                            topology_generator,
                            generation_generator,
                            admittance_generator,
                            processed_data,
                            file_paths["error_log"],
                            args.settings.include_dc_res,
                            jl,
                            shunt_generator=shunt_generator,
                        )
                    elif args.settings.mode == "pf":
                        processed_data = process_scenario_pf_mode(
                            net,
                            scenarios,
                            scenario_index,
                            topology_generator,
                            generation_generator,
                            admittance_generator,
                            processed_data,
                            file_paths["error_log"],
                            args.settings.include_dc_res,
                            args.settings.pf_fast,
                            args.settings.dcpf_fast,
                            jl,
                            args.settings.pf_solver,
                            meta=meta,
                            shunt_generator=shunt_generator,
                        )
                    else:
                        raise ValueError("Invalid mode!")

                    pbar.update(1)

                    if flush_every and (scenario_index + 1) % flush_every == 0:
                        _save_generated_data(
                            net,
                            processed_data,
                            file_paths,
                            base_path,
                            args,
                        )
                        processed_data = []

    # Save final data
    _save_generated_data(
        net,
        processed_data,
        file_paths,
        base_path,
        args,
    )

    return file_paths


def generate_power_flow_data_distributed(
    config: Union[str, Dict[str, Any], NestedNamespace],
) -> Dict[str, str]:
    """Generate power flow data based on the provided configuration using distributed processing.

    ``settings.process_backend`` selects ``multiprocessing_pool`` for a spawned
    Pool with live progress, or ``process_pool_executor`` (the default).
    Both backends share worker initialization, chunk boundaries, and seed policy.
    With ``settings.enable_checkpointing``, completed large chunks and the run
    seed are persisted; ``overwrite: false`` resumes compatible saved progress.
    An optional ``settings.scenario_timeout_sec`` skips a scenario that runs
    too long and saves that skip.

    Args:
        config: Configuration can be provided in three ways:
            1. Path to a YAML config file (str)
            2. Configuration dictionary (Dict)
            3. NestedNamespace object (NestedNamespace)
            The config must include settings, network, load, and perturbation configurations.

    Returns:
        Dictionary with paths to generated artifacts (same as generate_power_flow_data)

    Note:
        The function creates output files under {settings.data_dir}/{network.name}/raw/:

        - tqdm.log: Progress tracking
        - error.log: Error messages
        - args.log: Configuration parameters (YAML dump, appended per run)
        - config.yaml: Run configuration, rewritten each run
        - bus_data.parquet: Bus-level features for each scenario
        - branch_data.parquet: Branch-level features for each scenario
        - gen_data.parquet: Generator features for each scenario
        - y_bus_data.parquet: Nonzero Y-bus entries for each scenario
        - scenarios_{generator}.parquet: Load scenarios (per-element time series)
        - scenarios_{generator}.html: Load scenario plots
        - scenarios_{generator}.log: Load scenario generation notes
    """
    # Setup environment
    args, base_path, file_paths, seed = _setup_environment(
        config,
        allow_checkpointing=True,
    )

    scenario_count = args.load.scenarios
    large_chunk_size = args.settings.large_chunk_size
    configured_processes = args.settings.num_processes

    # Match np.array_split's balanced boundaries and preserve full-run chunking
    # and worker counts even when resuming.
    n_large_chunks = (scenario_count + large_chunk_size - 1) // large_chunk_size
    large_chunks = _split_range(0, scenario_count, n_large_chunks)
    checkpoint = None
    if args.settings.enable_checkpointing:
        checkpoint = GenerationCheckpoint.load(Path(base_path), args.to_dict())
        if checkpoint is None:
            checkpoint = GenerationCheckpoint.create(
                Path(base_path),
                args.to_dict(),
                seed,
            )
        else:
            checkpoint.recover()
        if checkpoint.state.next_chunk == n_large_chunks:
            print("All large chunks are already checkpointed; generation is complete.")
            return file_paths

    # Prepare network and scenarios
    net, scenarios, meta = _prepare_network_and_scenarios(
        args,
        file_paths,
        seed,
        read_scenarios_from_file=(
            args.settings.read_scenarios_from_file
            and checkpoint is not None
            and checkpoint.state.next_chunk > 0
        ),
    )

    # Initialize topology generator
    topology_generator = initialize_topology_generator(args.topology_perturbation, net)

    # Initialize generation generator
    generation_generator = initialize_generation_generator(
        args.generation_perturbation,
        net,
    )

    # Initialize admittance generator
    admittance_generator = initialize_admittance_generator(
        args.admittance_perturbation,
        net,
    )

    # Initialize shunt generator (the section is optional)
    shunt_generator = initialize_shunt_generator(
        getattr(args, "shunt_perturbation", None),
        net,
    )

    max_large_chunk_size = max(stop - start for start, stop in large_chunks)
    worker_count = min(configured_processes, max_large_chunk_size)
    process_backend = getattr(args.settings, "process_backend", "process_pool_executor")
    use_multiprocessing = process_backend == "multiprocessing_pool"
    scenario_timeout = getattr(args.settings, "scenario_timeout_sec", None)

    # pp_net wraps JVM state and cannot cross process boundaries. Spawned
    # workers reload it once from network_path; the in-process path can reuse it.
    worker_meta = (
        meta
        if worker_count == 1 and not use_multiprocessing
        else {key: value for key, value in meta.items() if key != "pp_net"}
    )
    worker_initargs = (
        args.settings.mode,
        net,
        topology_generator,
        generation_generator,
        admittance_generator,
        file_paths["error_log"],
        args.settings.include_dc_res,
        args.settings.pf_fast,
        args.settings.dcpf_fast,
        file_paths["solver_log_dir"],
        args.settings.max_iter,
        seed,
        args.settings.pf_solver,
        worker_meta,
        args.settings.opf_formulation,
        args.settings.coinhsl.to_dict(),
        shunt_generator,
    )

    with open(file_paths["tqdm_log"], "a", encoding="utf-8") as f:
        with tqdm(
            total=scenario_count,
            desc="Processing scenarios",
            file=Tee(sys.stdout, f),
            miniters=5,
        ) as pbar:

            def process_large_chunks(
                executor: Optional[ProcessPoolExecutor] = None,
                pool: Optional[Pool] = None,
                progress_queue: Optional[Any] = None,
                timed_pool: Optional[ScenarioTimeoutPool] = None,
            ) -> None:
                for chunk_index, (large_start, large_stop) in enumerate(large_chunks):
                    if (
                        checkpoint is not None
                        and chunk_index < checkpoint.state.next_chunk
                    ):
                        pbar.update(large_stop - large_start)
                        continue
                    write_ram_usage_distributed(f)
                    chunk_size = large_stop - large_start
                    scenario_chunks = _split_range(
                        large_start,
                        large_stop,
                        min(worker_count, chunk_size),
                    )
                    results_by_start = {}

                    if timed_pool is not None:
                        tasks = [
                            (start, np.ascontiguousarray(scenarios[:, start:stop, :]))
                            for start, stop in scenario_chunks
                        ]
                        results_by_start = timed_pool.collect(tasks, pbar)
                    elif pool is not None:
                        tasks = [
                            (start, np.ascontiguousarray(scenarios[:, start:stop, :]))
                            for start, stop in scenario_chunks
                        ]
                        results_by_start = _collect_pool_results(
                            pool,
                            tasks,
                            progress_queue,
                            pbar,
                        )
                    elif executor is None:
                        for start, stop in scenario_chunks:
                            result = _process_scenario_worker(
                                (start, scenarios[:, start:stop, :]),
                            )
                            results_by_start[start] = result
                    else:
                        futures = {}
                        for start, stop in scenario_chunks:
                            # A contiguous slice is serialized roughly twice as
                            # fast as a strided view and contains only this task's
                            # scenarios, not the tensor for the entire run.
                            scenario_slice = np.ascontiguousarray(
                                scenarios[:, start:stop, :],
                            )
                            future = executor.submit(
                                _process_scenario_worker,
                                (start, scenario_slice),
                            )
                            futures[future] = (start, stop)

                        for future in as_completed(futures):
                            start, stop = futures[future]
                            try:
                                results_by_start[start] = future.result()
                            except Exception as error:
                                raise RuntimeError(
                                    f"Scenario worker failed for [{start}, {stop})",
                                ) from error

                    processed_data = []
                    for start in sorted(results_by_start):
                        (
                            returned_start,
                            processed_count,
                            error,
                            traceback_text,
                            local_processed_data,
                        ) = results_by_start[start]
                        if returned_start != start:
                            raise RuntimeError(
                                f"Scenario worker returned chunk {returned_start}, expected {start}",
                            )
                        if error is not None:
                            raise RuntimeError(
                                f"Scenario chunk starting at {start} failed: {error}\n"
                                f"{traceback_text}",
                            ) from error
                        if local_processed_data is None:
                            raise RuntimeError(
                                f"Scenario chunk starting at {start} returned no data",
                            )
                        if progress_queue is None and timed_pool is None:
                            pbar.update(processed_count)
                        processed_data.extend(local_processed_data)

                    # Save processed data
                    _save_generated_data(
                        net,
                        processed_data,
                        file_paths,
                        base_path,
                        args,
                    )
                    if checkpoint is not None:
                        checkpoint.commit(chunk_index + 1)

            if scenario_timeout is not None:

                def record_timeout(error: ScenarioTimeout) -> None:
                    """Persist a skipped load scenario before retrying the unsaved chunk.

                    Args:
                        error: Timed-out index, worker PID, and measured duration.
                    """
                    if checkpoint is not None:
                        checkpoint.record_skip(error.scenario_index)
                    record = {
                        "load_scenario_idx": error.scenario_index,
                        "seed": seed,
                        "elapsed_seconds": error.elapsed,
                        "timeout_seconds": scenario_timeout,
                        "worker_pid": error.worker_pid,
                        "recorded_at": datetime.now().isoformat(),
                    }
                    with open(file_paths["timeouts_log"], "a", encoding="utf-8") as log:
                        log.write(json.dumps(record) + "\n")
                        log.flush()
                        os.fsync(log.fileno())
                    message = f"{error}; skipping this load scenario and retrying its unsaved large chunk.\n"
                    with open(file_paths["error_log"], "a", encoding="utf-8") as log:
                        log.write(message)
                    print(message.rstrip(), flush=True)

                skipped = (
                    set(checkpoint.state.skipped_scenarios)
                    if checkpoint is not None
                    else set()
                )
                with ScenarioTimeoutPool(
                    context=multiprocessing.get_context("spawn"),
                    processes=worker_count,
                    initializer=_initialize_scenario_worker,
                    initargs=worker_initargs,
                    worker=_process_scenario_worker,
                    timeout=scenario_timeout,
                    skipped_scenarios=skipped,
                    on_timeout=record_timeout,
                ) as timed_pool:
                    process_large_chunks(timed_pool=timed_pool)
            elif use_multiprocessing:
                mp_context = multiprocessing.get_context("spawn")
                with mp_context.Manager() as manager:
                    progress_queue = manager.Queue()
                    with mp_context.Pool(
                        processes=worker_count,
                        initializer=_initialize_scenario_worker,
                        initargs=worker_initargs + (progress_queue,),
                    ) as pool:
                        process_large_chunks(pool=pool, progress_queue=progress_queue)
            elif worker_count == 1:
                # Avoid spawning a process, serializing state, and starting a
                # second Python interpreter when no parallelism was requested.
                _initialize_scenario_worker(*worker_initargs)
                process_large_chunks()
            else:
                mp_context = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=mp_context,
                    initializer=_initialize_scenario_worker,
                    initargs=worker_initargs,
                ) as executor:
                    process_large_chunks(executor)

    return file_paths
