# Shunt Perturbations

## Overview
Switchable capacitor and reactor banks are operated in discrete steps. Shunt perturbations set selected bus shunts to one of their steps, so the dataset covers several reactive compensation states for the same load and dispatch.

The section is optional. Without it, or with `type: none`, the bus shunts keep the values of the case file and no random number is drawn.

Values follow the MATPOWER bus table convention and are **absolute**: they replace the value of the bus, they are not added to it.

- `bs_steps_mvar`: reactive power injected at V = 1 p.u., in MVAr (positive for a capacitor, negative for a reactor).
- `gs_steps_mw` (optional, same length as `bs_steps_mvar`): active power consumed at V = 1 p.u., in MW. When absent, `GS` is left unchanged.

As for every bus, the applied values are written to the `GS` and `BS` columns of `bus_data`, in per unit on `baseMVA`.

A step configuration holds one step index per shunt bank. Every network reaching the shunt stage yields one variant per configuration:

- `sampling: uniform` draws `n_shunt_variants` configurations per network, each step index uniformly and independently (with replacement). The draws use the seeded NumPy random state of the pipeline.
- `sampling: listed` applies every row of `configurations`, in order, and draws nothing.

## Position in the pipeline

- PF mode: after the OPF and the topology perturbation, so the OPF set-points are computed with the base shunts and the power flow then sees the switched banks.
- OPF mode: after the admittance perturbation, so the OPF optimizes with the switched banks.

## Example

```yaml
shunt_perturbation:
  type: discrete_steps
  sampling: listed            # or: uniform
  shunts:
    - bus: 9                  # bus number as in the case file
      bs_steps_mvar: [0.0, 10.0, 19.0]
    - bus: 5
      bs_steps_mvar: [-5.0, 0.0]
      gs_steps_mw: [0.5, 0.0]
  configurations:             # listed only: one step index per bank
    - [0, 1]
    - [2, 0]
  # n_shunt_variants: 4       # uniform only
```

## Solver support

The modified bus shunts are passed to PowerModels (OPF and PF) and to lightsim2grid. The `powsybl` PF solver does not update shunts, so a non-`none` shunt perturbation with `mode: pf` and `pf_solver: powsybl` is rejected at configuration validation.
