# Generate

This module provides functions for generating power flow data.

## Reusing load scenarios on resume

`_prepare_network_and_scenarios` accepts a `read_scenarios_from_file` flag
(default `False`). When it is `True` and `scenarios_{generator}.parquet` already
exists, the scenarios are loaded from disk (via
`load_perturbation.scenarios_df_to_array`) instead of being regenerated, and the
generator and the scenario plot/write steps are skipped. The array's scenario
count must match `load.scenarios` or a `ValueError` is raised.

`generate_power_flow_data_distributed` drives this automatically: it passes
`read_scenarios_from_file=settings.read_scenarios_from_file and checkpoint is not None and checkpoint.state.next_chunk > 0`.
Enable it with the `settings.read_scenarios_from_file` configuration key to
resume a partially completed, checkpointed run without re-running the load
generator.

### `_setup_environment`

::: gridfm_datakit.generate._setup_environment

### `_prepare_network_and_scenarios`

::: gridfm_datakit.generate._prepare_network_and_scenarios

### `_save_generated_data`

::: gridfm_datakit.generate._save_generated_data

### `generate_power_flow_data`

::: gridfm_datakit.generate.generate_power_flow_data

### `generate_power_flow_data_distributed`

::: gridfm_datakit.generate.generate_power_flow_data_distributed

### `_collect_pool_results`

::: gridfm_datakit.generate._collect_pool_results
