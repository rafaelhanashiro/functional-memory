# Can polynomial attention adapt to the forecast day?

Opened 2026-12-14 · Exploratory

Does conditioning polynomial coefficients on the forecast day improve the
96-hour forecast more than conditioning exponential temperature? Does the
answer change with the number of heads or a linear forecast to correct?

## Comparison

The [Electricity study](../../../experiments/electricity/README.md) uses
336 hours of history, split into 42 eight-hour patches. The model predicts
the next 96 hours at every causal patch during training. At evaluation
only the final patch forecasts the four days. Day 1 means leads 1–24
from that origin, day 2 means 25–48, and so on.

All six variants use four layers of width 128. Polynomial coefficients
can depend on the input in every polynomial model. The variants differ
in what the forecast day can change in the last attention layer.

| Day conditioning | Unnormalized exponential | Unnormalized degree-four polynomial |
| --- | --- | --- |
| No day input to attention | `exp_base` | `poly_base` |
| Query | `exp_query` | `poly_query` |
| Query and kernel | `exp_temp` (temperature) | `poly_coeff` (coefficients) |

Each variant uses one, two and four heads at fixed width. Each forecasts
directly or adds a correction to a frozen ridge forecast fitted on training
windows for each available prefix length. The five paired seeds are 11,
23, 37, 53 and 71. The [selection](selection.yaml) names all 180 runs.
For each run the earliest minimum validation MSE over 10,000 updates
selects the checkpoint. The primary metric is mean standardized MSE over
40 unseen customers, each with 90 disjoint four-day target windows.

## Reading the results

The comparison is open pending the full paired grid. The primary contrast
is `poly_coeff` minus `exp_temp` at each head count and forecast mode.
A negative difference favors the polynomial. To isolate the added effect
of conditioning the kernel, also compare
`(poly_coeff − poly_query) − (exp_temp − exp_query)`. A negative value
means the polynomial gained more from the extra conditioning. Comparing
the primary gap at one head with the gap at four heads tests whether a
polynomial advantage is larger with fewer heads.

- `summary.csv` lists run IDs in seed order, mean overall and daily test
  MSE, sample standard deviation across seeds, and validation-best and
  terminal metrics separately. Cells with a numerical failure show the
  failed IDs and omit the cell estimates.
- `paired.csv` reports each contrast overall and by day. Each arm is
  identified by forecast mode, head count and variant. Rows with two arms
  report A − B. Rows with four report (A − B) − (C − D). Win counts
  count strictly negative differences after averaging over the other axis.
  A contrast with an incomplete cell stays marked incomplete.

The 95% intervals are the 2.5th and 97.5th percentiles of 10,000 paired
bootstrap draws. Each draw resamples seeds and customers independently
with replacement and uses their Cartesian product for all arms. The
intervals describe variation across seeds and customers conditional on
this split. They omit uncertainty over calendar periods and have no
multiple-comparison adjustment. A change in head count also changes the
dimension per head.

**Open decision.** Does the added coefficient conditioning justify testing
the approach on an independent collection of time series?

## Regeneration

From the checkout root, use the study environment. The initial selection
takes a file containing one explicit run ID per line, optionally followed
by the label printed by the allocator. Run this once when creating the grid.

```bash
scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity_horizon.report --select /path/to/run_ids.txt
```

While jobs run, inspect their outcomes without changing the selection.

```bash
scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity_horizon.report --status
```

Once all runs are terminal, pin the finished measurements and generate
the tables. For regeneration from already pinned data, use only the last command.

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/exploratory/electricity_horizon
scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity_horizon.report
```
