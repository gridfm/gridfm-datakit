# Shunt Perturbations

## Overview
Switchable capacitor and reactor banks are operated in discrete steps. Shunt perturbations set selected bus shunts to one of their steps, so the dataset covers several reactive compensation states for the same load and dispatch.

The section is optional. Without it, or with `type: none`, the bus shunts keep the values of the case file and no random number is drawn.

Values follow the MATPOWER bus table convention and are **absolute**: they replace the value of the bus, they are not added to it.

- `bs_steps_mvar`: reactive power injected at V = 1 p.u., in MVAr (positive for a capacitor, negative for a reactor).
- `gs_steps_mw` (optional, same length as `bs_steps_mvar`): active power consumed at V = 1 p.u., in MW. When absent, `GS` is left unchanged.

As for every bus, the applied values are written to the `GS` and `BS` columns of `bus_data`, in per unit on `baseMVA`.

A step configuration holds one step index per shunt bank. Like the admittance perturbation, the shunt perturbation draws one configuration for every network reaching it and yields that network once; it never creates extra samples:

- `sampling: uniform` draws the step index of every bank uniformly and independently.
- `sampling: listed` draws one row of `configurations` uniformly, so `configurations` lists the allowed combinations of steps.

The draws use the seeded NumPy random state of the pipeline.

## Position in the pipeline

A switched bank is part of the operating point, like the admittance values, so the OPF sees it.

- PF mode: after the admittance perturbation and before the OPF, so the OPF set-points are computed with the switched banks. The topology variants are created after the OPF and keep the switched banks.
- OPF mode: after the admittance perturbation, with one draw per topology variant.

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
  configurations:             # listed only: the allowed step indices, one per bank
    - [0, 1]
    - [2, 0]
```

## Solver support

The modified bus shunts are passed to PowerModels (OPF and PF) and to lightsim2grid. The `powsybl` PF solver does not update shunts, so a non-`none` shunt perturbation with `mode: pf` and `pf_solver: powsybl` is rejected at configuration validation.
