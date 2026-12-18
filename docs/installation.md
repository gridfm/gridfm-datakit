# Installation

1. ⭐ Star the [repository](https://github.com/gridfm/gridfm-datakit) on GitHub to support the project!

2. Make sure you have Python 3.10 to 3.14 installed. On Windows, CI tests only Python 3.12.

3. Install gridfm-datakit

```bash
python -m pip install --upgrade pip  # Upgrade pip
pip install gridfm-datakit
```

4. Install Julia with PowerModels and Ipopt
```bash
gridfm_datakit setup_pm
```

### Optional: lightsim2grid power flow solver

The `lightsim2grid` extra installs [lightsim2grid](https://github.com/Grid2op/lightsim2grid), an
alternative to PowerModels for solving the power flow (`settings.pf_solver: lightsim2grid`, see
[Power flow solver](manual/power_flow_solver.md)):

```bash
pip install 'gridfm-datakit[lightsim2grid]'
```

This installs lightsim2grid 1.3.2 or later.

### Optional: PowSyBl

To read XIIDM, CGMES, PSS/E or UCTE files, or to solve the power flow with PowSyBl, install the `powsybl` extra. See the [PowSyBl](manual/powsybl.md) page.

```bash
pip install 'gridfm-datakit[powsybl]'
```

### Optional: dynamic (time-domain) simulation

Dynamic simulation needs two extra things on top of the base install. See the
[Dynamic Simulation](manual/dynamic_simulation.md) page for the full setup.

1. The `dynamic` extra, which pulls in `pypowsybl` and `zarr`:

    ```bash
    pip install 'gridfm-datakit[dynamic]'
    ```

2. A local [Dynawo](https://dynawo.github.io/install/) installation. It is a
   native solver and is **not** bundled with pypowsybl. Extract a release (e.g.
   to `~/dynawo`) and declare it to powsybl in `~/.itools/config.yml`:

    ```yaml
    dynawo:
      homeDir: /path/to/dynawo
      debug: false
    ```

Verify both are usable:

```bash
python -c "from gridfm_datakit.dynamic.dynawo.api import check_dynawo_available; check_dynawo_available()"
```

### For Developers

To install the latest development version from GitHub, follow these steps instead of step 3.


```bash
git clone https://github.com/gridfm/gridfm-datakit.git
cd "gridfm-datakit"
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip  # Upgrade pip to ensure compatibility with pyproject.toml
pip3 install -e '.[test,dev]'
```
