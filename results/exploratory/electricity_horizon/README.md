# Can polynomial attention adapt to the forecast day?

Opened 2026-12-14 · Exploratory

Does giving the forecast day to polynomial coefficients help beyond
giving it to the query? How do these models compare with an exponential
kernel whose temperature depends on the day?

Across the three sizes, the mean effect of conditioning the coefficients
was small. The paired 95% interval included zero at every size after
averaging over head counts. These results use the original calibration
protocol described in the [study](../../../experiments/electricity/README.md#original-comparison-with-rms-calibration).

## Four-layer findings

All 90 runs completed 10,000 updates. With four heads, exponential
attention with day-dependent temperature beat the fully conditioned
polynomial by 0.00526 sMSE (paired 95% interval 0.00203 to 0.00906).
The one- and two-head intervals included zero.

Each cell shows mean test MSE across the same five seeds, lower is better.
The two base columns have separate output columns for each lead. They
share one final hidden state across the 96 leads. The other four models
can read history separately for each of four forecast days.

| Prediction | Heads | Exp base | Poly base | Exp query | Poly query | Exp temperature | Poly coefficients |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 1 | 0.12830 | 0.12747 | 0.12453 | 0.12414 | 0.12449 | 0.12373 |
| Direct | 2 | 0.12370 | 0.12679 | 0.12355 | 0.12491 | 0.12312 | 0.12398 |
| Direct | 4 | 0.12214 | 0.12467 | 0.12061 | 0.12297 | 0.11993 | 0.12519 |

![Direct forecast comparisons across head counts](conditioning.png)

At this size, conditioning only the polynomial query on the day reduced
sMSE by 0.00230 on average over head counts (95% interval for the change
−0.00452 to −0.00048). Adding the day to the coefficients changed it by
+0.00030 (−0.00077 to +0.00149).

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

Each variant uses one, two and four heads at fixed width. The paired
seeds are 11, 23, 37, 53 and 71. The [selection](selection.yaml) names
all 90 runs.
For each run the earliest minimum validation MSE over 10,000 updates
selects the checkpoint. The primary metric is mean standardized MSE over
40 unseen customers, each with 90 disjoint four-day target windows.

## Reading the results

The primary contrast is `poly_coeff` minus `exp_temp` at each head count.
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

The [larger grids](selection_scaled.yaml) repeat all six variants across
one, two and four heads and five paired seeds. Each shape has 90 completed
runs of 10,000 updates. The 6.9M model has eight layers of width 256 and
the 23M model has twelve layers of width 384. All models use the same
validation rule, customers and dates as the four-layer comparison.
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

![Paired differences for both larger models](conditioning_scaled.png)

The 23M two-head polynomial had higher error than its exponential
control by 0.00246 (95% interval 0.00103 to 0.00397). The other five
intervals included zero.

Comparing polynomial models with day-dependent queries, also giving
the day to the coefficients changed the pooled sMSE by −0.00014 at
[6.9M](pooled_l8_d256.csv) and −0.00056 at [23M](pooled_l12_d384.csv).
Both intervals included zero. The open question is whether any
head-count differences persist across independent test periods.

## Regeneration

Run from the repository root. Both commands verify pinned measurements
and produce summary, paired and pooled tables along with the figures.
The larger models use the suffixes `_l8_d256` and `_l12_d384`.

```bash
py=scaffolds/transformer/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
"$py" -m results.exploratory.electricity_horizon.report
"$py" -m results.exploratory.electricity_horizon.report --scaled
```
