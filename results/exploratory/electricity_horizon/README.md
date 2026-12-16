# Can polynomial attention adapt to the forecast day?

Opened 2026-12-14 · Exploratory

Does conditioning polynomial coefficients on the forecast day improve the
96-hour forecast more than conditioning exponential temperature? Does the
answer change with the number of heads or a linear forecast to correct?

## Findings

All 180 runs completed 10,000 updates. **Correcting a ridge forecast
helped consistently. Conditioning polynomial coefficients on the day had
little average effect.** The main evidence for a polynomial advantage
came from the two-head residual model. With four heads and direct
forecasts the advantage went the other way.

### Matched comparisons

Each cell shows mean test MSE across the same five seeds, lower is better.
The two base columns have separate output columns for each lead. They
share one final hidden state across the 96 leads. The other four models
can read history separately for each of four forecast days.

| Prediction | Heads | Exp base | Poly base | Exp query | Poly query | Exp temperature | Poly coefficients |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 1 | 0.12830 | 0.12747 | 0.12453 | 0.12414 | 0.12449 | 0.12373 |
| Direct | 2 | 0.12370 | 0.12679 | 0.12355 | 0.12491 | 0.12312 | 0.12398 |
| Direct | 4 | 0.12214 | 0.12467 | 0.12061 | 0.12297 | 0.11993 | 0.12519 |
| Residual | 1 | 0.11824 | 0.11761 | 0.11805 | 0.11760 | 0.11782 | 0.11747 |
| Residual | 2 | 0.11803 | 0.11727 | 0.11760 | 0.11739 | 0.11826 | 0.11645 |
| Residual | 4 | 0.11704 | 0.11710 | 0.11648 | 0.11703 | 0.11654 | 0.11717 |

![Paired changes in test MSE for day-dependent polynomial coefficients against two controls](conditioning.png)

The left panel compares the two fully conditioned models. The right
panel isolates the added day input to the polynomial coefficients while
keeping day-dependent queries. Green and orange mark intervals below and
above zero, respectively. Gray intervals include zero.

- **Two heads with ridge correction.** The polynomial reduced MSE by
  1.53% over the exponential temperature control. It won on all five
  seeds and 34 of 40 customers. The paired difference was −0.00181
  (95% interval −0.00314 to −0.00058). The daily differences were
  −0.00105, −0.00130, −0.00202 and −0.00286. Only days 3 and 4 had
  intervals wholly below zero.
- **Four heads with direct forecasts.** The polynomial increased MSE
  by 4.38% relative to exponential attention. The difference was +0.00526
  (+0.00203 to +0.00906). The exponential won on four seeds and
  39 customers. The polynomial also lost to its own query-only control
  by 0.00222 (+0.00043 to +0.00447).
- The other four primary intervals included zero. The gap favored
  polynomial more at one head than at four in the direct comparison,
  largely because it lost at four. Neither one-head comparison
  established a clear win. The two-head residual polynomial had the
  lowest observed test mean, only 0.000032 below the four-head residual
  exponential with day-dependent queries. These are test rankings.
  Mean validation MSE favored one-head residual exponential attention
  with temperature.

### How much did the coefficients contribute?

In the two-head residual setting, adding the day to polynomial
coefficients lowered MSE by 0.00094 (−0.00201 to +0.00012).
Adding the temperature increased exponential MSE by 0.00066
(−0.00034 to +0.00148). The difference between these changes
was −0.00160 (−0.00284 to −0.00040). Both changes contributed to
the head-to-head gap. Neither within-family change had a clear sign
on its own. The temperature takes both the input and day, while the
polynomial coefficients already depend on the input in the control.

Averaging the six head-count and prediction settings equally, the
polynomial query-only and coefficient models scored 0.120674 and
0.120666. The change was −0.000008 (−0.000525 to +0.000589).
The fully conditioned exponential averaged 0.120027, giving a
polynomial minus exponential gap of +0.000639 (−0.000393 to +0.001927).
Day-specific queries helped both families most clearly with a single
head and direct forecasts, reducing error by 2.94% for exponential
and 2.61% for polynomial. Day-specific reads use more computation
than the base models at a fixed number of updates.

### What did the ridge forecast contribute?

Residual prediction lowered the 336-hour test MSE for all 90 matched
pairs of training runs. The equal-weight mean fell from 0.124124 to
0.117397, a 5.42% reduction (difference −0.00673, interval −0.01134
to −0.00294). The average reduction held on 23 of the 40 customers.
The [original 336-hour ridge baseline](../electricity/README.md)
alone scored 0.11822. The residual pipeline adds a training-only
ridge fit on 640,000 sampled windows. Neural updates and parameter
counts match the direct arms within a variant and head count.

All 15 pairs of fully conditioned models in residual mode used matching
ridge weight hashes. One query-only exponential control at two heads
and seed 71 had a different hash on another CPU. Recomputing the fit with
OpenBLAS dispatch set to Haswell and SkylakeX reproduced the two hashes.
The largest absolute coefficient difference was below 8 × 10⁻⁹.
This control enters the estimate of the incremental effect of
conditioning and leaves the primary comparison unchanged.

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

The primary contrast is `poly_coeff` minus `exp_temp` at each head count and forecast mode.
A negative difference favors the polynomial. To isolate the added effect
of conditioning the kernel, also compare
`(poly_coeff − poly_query) − (exp_temp − exp_query)`. A negative value
means the polynomial gained more from the extra conditioning. Comparing
the primary gap at one head with the gap at four heads tests whether a
polynomial advantage is larger with fewer heads.

- [Summary](summary.csv) lists run IDs in seed order, mean overall and daily test
  MSE, sample standard deviation across seeds, and validation-best and
  terminal metrics separately. Cells with a numerical failure show the
  failed IDs and omit the cell estimates.
- [Paired comparisons](paired.csv) report each contrast overall and by day. Each arm is
  identified by forecast mode, head count and variant. Rows with two arms
  report A − B. Rows with four report (A − B) − (C − D). Win counts
  count strictly negative differences after averaging over the other axis.
  A contrast with an incomplete cell stays marked incomplete.
- [Pooled comparisons](pooled.csv) give descriptive follow-up averages across
  settings before resampling. Each seed and customer keeps its identity
  across the entire grid.

The 95% intervals are the 2.5th and 97.5th percentiles of 10,000 paired
bootstrap draws. Each draw resamples seeds and customers independently
with replacement and uses their Cartesian product for all arms. The
intervals describe variation across seeds and customers conditional on
this split. They omit uncertainty over calendar periods and have no
multiple-comparison adjustment. A change in head count also changes the
dimension per head.

**Open decision.** The two-head residual result warrants a matched
replication on independent customers or a new dataset. Retain the
query-only controls and test the last two days separately before
recommending day-dependent coefficients more broadly.

## Replication at two larger sizes

The [larger grids](selection_scaled.yaml) repeat the six attention variants,
three head counts, two forecasting modes and five paired seeds separately
for eight layers at width 256 and twelve layers at width 384. The 360 runs
use the original customers, calendar periods and checkpoint rule. Each
shape uses a peak learning rate of 0.0001 for every arm, following the
earlier validation results at these sizes. The four-layer grid used 0.001.
Comparisons across shapes therefore vary the rate as well as depth,
width and channels per head. The shared test set limits conclusions about
generalization to additional customers and dates.

At each size, inspect the two-head residual comparison for days 3 and 4
and the four-head direct comparison as well as the overall six matched
contrasts. Compare each fully conditioned model to its day-dependent
query control to separate the changes in the two families. A smaller
error for the polynomial against exponential attention can also reflect
an increase in error from adding temperature.

The scaled report writes the same three tables for each shape, with
suffixes `_l8_d256` and `_l12_d384` on `summary`, `paired` and `pooled`.
It excludes incomplete five-seed cells from estimates, retains the failed
run IDs, and marks comparisons that require a missing estimate incomplete.
Only the four-layer report generates the figure above.

## Regeneration

Run from the checkout root to rebuild the four-layer tables and figure from
the pinned selection. The report verifies each selected source before
computing scores.

```bash
scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity_horizon.report
```

For the two larger shapes the initial selection takes the allocator's
output with one explicit run ID per line, optionally followed by its label.
Create it once on the fresh runs and inspect live counts without changing
the selection.

```bash
scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity_horizon.report --scaled --select /path/to/run_ids.txt
scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity_horizon.report --scaled --status
```

After every run reaches a terminal outcome, pin the completed measurements.
Use only the last command to regenerate the scaled tables from pinned data.

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/exploratory/electricity_horizon
scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity_horizon.report --scaled
```
