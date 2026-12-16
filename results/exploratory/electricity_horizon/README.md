# Can polynomial attention adapt to the forecast day?

Opened 2026-12-14 · Exploratory

Does conditioning polynomial coefficients on the forecast day improve the
96-hour forecast more than conditioning exponential temperature? Does the
answer change with the number of heads or a linear forecast to correct?

The [two larger grids](#replication-at-two-larger-sizes) add 360 runs.
The five-seed results show no consistent benefit from giving the
forecast day to polynomial coefficients beyond the day-dependent query.

## Four-layer findings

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

## Replication at two larger sizes

**All 360 runs finished. The two-head residual polynomial had lower mean
test error at both sizes. The data give little evidence that conditioning
its coefficients on the day explains that advantage, or that the advantage
grows with size or forecast distance.**

The [larger grids](selection_scaled.yaml) repeat all six variants across
one, two and four heads, direct and residual forecasts, and five paired
seeds. Each shape has 180 runs of 10,000 updates. The 6.9M model has eight
layers of width 256 and the 23M model has twelve layers of width 384. All
180 residual runs used identical ridge weights. Checkpoints follow the
same validation rule and all models use the original customers and dates.
Both larger shapes use the peak rate of 0.0001 selected in the earlier
validation study. The four-layer comparison used 0.001. Comparisons with
the four-layer model therefore also change the learning rate. Changing
width at fixed head count changes channels per head.

### Fully conditioned models

Each row compares Exp with a day-dependent temperature to Poly with
day-dependent coefficients. Both use day-dependent queries. Entries are
five-seed mean test MSE on 40 unseen customers. The change is
100 × (Poly / Exp − 1), so negative values favor Poly.

| Forecast | Heads | 6.9M Exp | 6.9M Poly | Change | 23M Exp | 23M Poly | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 1 | 0.120650 | 0.120099 | −0.46% | 0.118283 | 0.117396 | −0.75% |
| Direct | 2 | 0.118836 | 0.120630 | +1.51% | 0.117206 | 0.119670 | +2.10% |
| Direct | 4 | 0.118709 | 0.120471 | +1.48% | 0.116008 | 0.117425 | +1.22% |
| Residual | 1 | 0.118195 | 0.117987 | −0.18% | 0.117224 | 0.117098 | −0.11% |
| Residual | 2 | 0.117643 | 0.116836 | −0.69% | 0.117738 | 0.116144 | −1.35% |
| Residual | 4 | 0.116780 | 0.116322 | −0.39% | 0.116368 | 0.116029 | −0.29% |

![Paired differences for both model sizes against the exponential and polynomial controls](conditioning_scaled.png)

Poly had lower mean MSE in all six residual comparisons. Every one of
their paired 95% intervals included zero. The only one of the twelve
primary intervals excluding zero favored **Exp in 23M direct forecasts
with two heads**. Exp won all five seeds and 37 of 40 customers. Poly
minus Exp was +0.002464 (+0.001028 to +0.003968). The earlier four-head
direct disadvantage for Poly remained smaller in both larger models and
both intervals included zero. These are unadjusted intervals across many
comparisons.

### Two-head residual forecasts by day

Poly won 3 of 5 seeds and 32 of 40 customers at 6.9M, and 4 of 5 seeds
and 34 of 40 customers at 23M. The paired MSE differences were −0.000807
(−0.002463 to +0.000873) and −0.001593 (−0.003666 to +0.000585).
The earlier four-layer reduction of 1.53% thus repeated in direction
with more uncertainty.

| Change in MSE relative to Exp | Day 1 | Day 2 | Day 3 | Day 4 |
| --- | ---: | ---: | ---: | ---: |
| 6.9M | −0.12% | −0.96% | −0.94% | −0.63% |
| 23M | −1.29% | −1.75% | −1.26% | −1.18% |

The largest relative improvement came on day 2 at each size. All eight
daily intervals included zero. In an [exploratory paired analysis](two_head_residual_interactions.csv)
we subtracted the day 1 Poly minus Exp gap from the day 4 gap, preserving
the same customers and seeds in each draw. The change was −0.000767
(−0.002589 to +0.000798) at 6.9M and −0.000452 (−0.003156 to +0.002247)
at 23M. The change in the overall gap from 6.9M to 23M was −0.000786
(−0.002628 to +0.000875). These intervals allow both growth and shrinkage
of the advantage.

### Does conditioning the coefficients account for the gain?

The two-head residual ablation at 23M helps separate the attention family
from the effect of giving the coefficients a forecast day.

| Day input to attention | Exp | Poly | Poly minus Exp |
| --- | ---: | ---: | ---: |
| None | 0.117710 | 0.115770 | −0.001941 |
| Query only | 0.117238 | 0.116145 | −0.001093 |
| Query and kernel | 0.117738 | 0.116144 | −0.001593 |

With no day input to attention, Poly won all five seeds and 38 of 40
customers (−0.003273 to −0.000851). With day in the query only, Poly
again won all five seeds (−0.002141 to −0.000305). Giving the day to
the coefficients changed Poly MSE by less than 0.000001. Giving it to
the temperature raised Exp MSE by 0.000500. At 6.9M the corresponding
changes were −0.000417 and +0.000491. All four incremental intervals
included zero.

Across the six settings at each size, equally weighted, Poly with
day-dependent coefficients had 0.22% and 0.13% higher MSE than Exp with
day-dependent temperature. Within each family, adding day information
beyond the query lowered mean Poly MSE by 0.08% and 0.20% and Exp MSE
by 0.05% and 0.18%. The differences between those **absolute** changes
were −0.000034 (−0.001254 to +0.001059) and −0.000019 (−0.000758 to
+0.000702). A few settings differed. At 23M, day-dependent coefficients
helped Poly over query alone in one- and four-head direct forecasts and
hurt it with four heads on residuals.

### Ridge correction and model selection

Ridge correction lowered mean MSE by 2.48% at 6.9M (0.120105 to 0.117123)
and 0.96% at 23M (0.117883 to 0.116757). Both intervals included zero.
The effect was smaller than the earlier 5.42% reduction. The lowest test
means occurred with four-head residual forecasts at both sizes. At 6.9M
this was Exp without day input to attention (0.115822), and at 23M it
was Poly with day in the query only (0.115099). Selecting the lowest
mean validation MSE instead favored base Exp in both grids, with one
head and ridge correction at 6.9M (test 0.117822) and four heads and
direct forecasts at 23M (test 0.116474). The test rankings are descriptive.

| Model | Per-variant scores and run IDs | Paired intervals | Pooled comparisons |
| --- | --- | --- | --- |
| 6.9M | [Summary](summary_l8_d256.csv) | [Paired](paired_l8_d256.csv) | [Pooled](pooled_l8_d256.csv) |
| 23M | [Summary](summary_l12_d384.csv) | [Paired](paired_l12_d384.csv) | [Pooled](pooled_l12_d384.csv) |

**Open decision.** Test the 23M two-head residual family comparison on
an independent panel of customers or dates. Use the base and query-only
arms as controls. The current shared test panel gives little reason to
adopt day-dependent coefficients as the default.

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
Use only the last command to regenerate the scaled tables, interaction
checks and figure from pinned data.

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/exploratory/electricity_horizon
scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity_horizon.report --scaled
```
