# Power flow solver

In `mode: "pf"` the power flow of every perturbed network is solved by the engine chosen with
`settings.pf_solver`. The OPF that gives the generator set points is **always** solved by
PowerModels.jl, whatever the value of this parameter.

```yaml
settings:
  pf_solver: "lightsim2grid" # options: powermodel (default), powsybl, lightsim2grid
```

| `pf_solver` | Engine | Extra to install |
|---|---|---|
| `powermodel` (default) | PowerModels.jl, through Julia. `pf_fast` and `dcpf_fast` choose between the direct and the optimizer-based solvers | none |
| `powsybl` | pypowsybl (Open Load Flow). Needs the network to be loaded with `network.reader: powsybl` | `pip install 'gridfm-datakit[powsybl]'` |
| `lightsim2grid` | [lightsim2grid](https://github.com/Grid2op/lightsim2grid) (C++, no Julia for the power flow) | `pip install 'gridfm-datakit[lightsim2grid]'` |

## Reactive power limits

By default the power flow keeps every PV bus at its voltage set point, whatever reactive power
its generators must give. With `enforce_q_limits: true` the generator reactive limits
(`min_q_mvar`, `max_q_mvar`) are enforced instead:

```yaml
settings:
  mode: "pf"
  pf_solver: "lightsim2grid" # or powermodel, powsybl
  enforce_q_limits: true
```

When the generators of a PV bus need more reactive power than the sum of their limits, the bus
is switched to PQ and each of its generators is held at its own limit. The power flow is then
solved again, until no PV bus is over its limits. A bus that has been switched stays PQ, even if
its voltage would then let it come back. The reference bus is never limited: its generators
take whatever reactive power balances the network.

- `lightsim2grid` does it inside the solver (the `ReactiveLimits` outer loop, lightsim2grid
  1.3 or later). `powsybl` does it inside Open Load Flow (`use_reactive_limits`, with
  `reactiveLimitsMaxPqPvSwitch` set to 0 so a switched bus is not switched back), with the
  reactive limits of the reference bus generators lifted. `powermodel` runs the same loop
  around the PowerModels power flow. All three give the same buses, and the same voltages
  within the tolerance of each solver.
- With `enforce_q_limits: false` no solver applies the limits. For `powsybl` this means
  `use_reactive_limits` is turned off, whereas pypowsybl turns it on by default.
- On a PV bus that stays PV and has several generators, the split of the bus reactive power
  between them depends on the solver.
- The result is described by the `bus_type_final`, `vg_setpoint` and `q_limited` columns (see
  [Outputs](outputs.md)).
- It is only available in `mode: pf`. Some perturbed networks have no solution once the limits
  are enforced; like any other failed power flow they are logged in `error.log` and skipped.

## CoinHSL for Ipopt

CoinHSL can replace Ipopt's default linear solver. Install a compatible shared
library for your platform, then add these settings to your configuration:

```yaml
settings:
  coinhsl:
    enabled: true
    linear_solver: "ma57"
    hsllib: "/path/to/libcoinhsl.so"
```

Supported names are `ma27`, `ma57`, `ma77`, `ma86`, and `ma97`. The library must
provide the selected solver. Relative paths resolve from the working directory;
each worker must be able to access the file. Configuration validation checks
that the file exists before overwriting output. Ipopt checks compatibility when
it loads the library.

CoinHSL is disabled by default. Enabling it applies to all Ipopt-based AC/DC OPF
and non-fast AC/DC PF solves, including load-scaling OPF and the initial OPF for
dynamic generation. Direct fast PF, PowSyBl, LightSim2Grid, and Dynawo use their
own solvers. To use CoinHSL for PowerModels PF as well as OPF, set `pf_fast: false`
and `dcpf_fast: false`.

## lightsim2grid

The network is read with the native reader, and only the power flow solver changes:

```yaml
network:
  source: "pglib"
  name: "case118_ieee"

settings:
  mode: "pf"
  pf_solver: "lightsim2grid"
  include_dc_res: true # the DC power flow is solved by lightsim2grid too
```

### How the network is converted

The lightsim2grid model is built straight from the bus, generator and branch arrays of the
[`Network`](../components/network.md), so it is the network that the perturbations have
modified (loads, admittances, generator set points, outages). Buses and generators keep their order,
and each branch becomes a powerline or a transformer (a branch with a non zero tap or phase
shift is a transformer).

The model is not rebuilt for every perturbation: what changed since the previous power flow
(branch impedances and statuses, generator statuses and set points, loads) is pushed into the same
model, which lets lightsim2grid keep its solver state. It is rebuilt only if something that cannot
be pushed changed (the network topology, a tap ratio or a phase shift, the shunts, the bus types,
which buses have a load, or the slack generators). The model is kept by each worker process, so it
is also reused from one scenario to the next.

!!! note "Versions"
    `pf_solver: lightsim2grid` needs lightsim2grid 1.3.2 or later, which the `lightsim2grid`
    extra installs (see [Installation](../installation.md#optional-lightsim2grid-power-flow-solver)).

### Differences with PowerModels

- **AC**: the results agree with those of the fast PowerModels power flow (`pf_fast: true`). On
  case14 the difference is below `1e-6` on all the bus, generator and branch quantities.
- **DC**: the two solvers do not use the same DC model. lightsim2grid uses the MATPOWER one
  (susceptance `1 / (x * tap)`) whereas PowerModels uses `x / (r^2 + x^2)`, so the DC angles and
  flows differ, more on networks with large resistances.
- **Slack**: the active power imbalance is shared equally by the in-service generators
  connected to the reference bus.
- **No optimizer**: there is no equivalent of `pf_fast: false`, and `pf_fast` / `dcpf_fast`
  are ignored.
