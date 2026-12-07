# Static polynomial coefficients over training

Opened 2026-12-06. When Transformer++ learns static coefficients from Taylor initialization, how does the polynomial change the weights assigned to negative scores?

The [original static run](../../../../runs/r9c69dd7cfc8d/) learns a degree-eight polynomial per head at key width 64. The heatmap shows the mean percent change in each coefficient from its Taylor value $1/r!$ at five updates. The curves evaluate the polynomial separately for all 210 layer–head pairs at fixed scores of −1, −2 and −4, then take the median at each validation checkpoint. Step zero comes from the initialization.

![Changes in static polynomial coefficients and the resulting attention weights at fixed negative scores](static_coefficient_dynamics.png)

At update 400, the mean coefficients of degrees 1, 3, 5 and 7 had risen, and degrees 0, 2 and 4 had fallen. The median weight at score −1 stayed positive. At −4 it started at +0.530, reached −2.902 at update 3,000, and ended at −2.193. The analysis holds scores fixed to isolate the change in the polynomial. It gives every head equal weight and does not measure how frequently these scores occur during training.

From the repository root, this command reproduces the figure using the [pinned selection](selection.yaml).

```bash
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.results.diagnostics.learning_dynamics.static_coefficient_dynamics.plot
```
