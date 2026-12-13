# Polynomial attention for oil-temperature forecasting

Opened 2026-12-13 · Exploratory · [Study and reproduction](../../../experiments/etth1/README.md)
· [Run index](../../../experiments/etth1/runs.csv) · [Pinned inputs](selection.yaml)

**Question.** Does degree-four polynomial attention improve direct forecasts
of hourly oil temperature? The main benchmark predicts 96 hours from 336
observed hours at one station. The models train from scratch. We compare
learned static and tanh query-dependent polynomials with softmax and
unnormalized exponential attention. The exponential provides the closest
control for changing the attention function because it shares per-head
output scaling with both polynomials.

## Main result

**Both polynomials reduced MSE by about 10% relative to softmax after
validation selection.** The unnormalized exponential was slightly better
than either polynomial. A direct ridge regression had the lowest test
MSE. This supports using the exponential as a control in future experiments.
The gain over softmax alone does not establish a polynomial advantage.

Each method had the same 12 settings and ten seeds per setting. For each
method we selected the setting with lowest mean validation MSE across
seeds. All four selected the same recipe. Center the history on the last
reading, group it into 42 eight-hour patches, predict changes from that
last reading and use peak learning rate 0.0001. The seed means and sample
standard deviations below use each run's validation-best epoch.

| Method | Validation MSE | Test MSE ± seed SD | Test MAE | Lower MSE than softmax |
|---|---:|---:|---:|---:|
| Ridge regression | — | **0.05795** | **0.18049** | 10/10 |
| Unnormalized exponential | 0.09921 | 0.06235 ± 0.00267 | 0.19547 | 9/10 |
| Static polynomial | **0.09883** | 0.06346 ± 0.00568 | 0.19637 | 9/10 |
| Query polynomial | 0.09896 | 0.06365 ± 0.00452 | 0.19686 | 10/10 |
| Softmax | 0.10039 | 0.07098 ± 0.00507 | 0.21110 | — |

Ridge is a single deterministic fit with a validation-selected penalty
of 0.01. Its reported wins compare that one prediction per origin with
each trained softmax seed. Against the exponential, the static polynomial
won 5/10 seeds and the query polynomial won 4/10. The query polynomial
had lower MSE than the static polynomial in 3/10. See the [recipe
ranking](grid.csv) and [paired differences](grid_paired.csv).

![Validation and test MSE by input representation, patch length and learning rate](grid.png)

Validation chose the same representation for all four mechanisms even
though the lowest test score for a particular model sometimes occurred
in a different row. The boxes carry the validation choice into the test
panel. Every comparison uses training-only standardization and the same
forecast origins within a task.

## Does the result depend on the forecast representation?

For the separate, fixed panel, we use one reading per token and peak
learning rate 0.001. These are the settings of the original comparison,
before extending the tuning grid. The query polynomial
beat softmax in **10 of 10 seeds** when both predicted changes from the
original inputs. Its mean squared error fell by 31.5% relative to softmax.
The gap shrank on later dates and changed sign at the second station.
Ridge regression had lower mean error than every neural method in this
fixed comparison on all three evaluations.

![ETTh1 daily means and matched test scores on both stations](temporal.png)

| Predict changes with original inputs | ETTh1 test | ETTh1 later | ETTh2 transfer |
|---|---:|---:|---:|
| Softmax | 0.09771 | 0.09290 | 0.39268 |
| Unnormalized exponential | 0.07820 | 0.09603 | 0.40126 |
| Static polynomial | 0.07610 | 0.10205 | 0.40054 |
| Query polynomial | 0.06689 | 0.09112 | 0.40267 |
| Linear ridge | 0.05795 | 0.07636 | 0.21344 |
| Repeat the last day | 0.07145 | 0.12910 | 0.24639 |
| Repeat the last value | 0.06926 | 0.11837 | 0.47091 |
| Query beats softmax, paired seeds | 10/10 | 4/10 | 5/10 |
| Query beats unnormalized exponential, paired seeds | 7/10 | 7/10 | 5/10 |

All error entries are MSE, averaged over hourly origins and leads, then
over the ten seeds. Lower is better. All three evaluations use the ETTh1
training mean and standard deviation. Compare methods within a column.
The second station has a different target distribution. See [MSE, MAE and
seed variation](temporal.csv) and [paired differences](temporal_pairs.csv).

On later ETTh1 dates, the query polynomial had slightly lower MSE than
softmax while its MAE was slightly higher (0.23490 versus 0.23414).
It beat softmax on 18 of 31 disjoint four-day forecasts after averaging
errors across seeds. On ETTh2 it won 18 of 30 such blocks but had higher
overall MSE. Winning more blocks can coexist with larger errors in the
remaining blocks. These block counts describe variation over time.

## What the input representation explains

* **Predict levels.** With raw standardized inputs, softmax scored 0.21737,
  query polynomial 0.26528 and static polynomial 0.30993. Every neural
  method lost to simply repeating the last observation (0.06926). The
  benchmark period averaged 1.34 training standard deviations below the
  training mean. Illustrative level forecasts often missed that shift.
* **Predict changes.** Adding the last observed reading to every output
  lowered the query polynomial's mean MSE from 0.26528 to 0.06689.
  The polynomial then beat softmax at 94 of 96 leads. Ridge still had
  lower mean MSE than the query polynomial at every lead.
* **Also center the inputs.** Subtracting the last value from every input
  moved softmax to 0.06836, query polynomial to 0.06912 and static
  polynomial to 0.07024. The query polynomial beat softmax in four seeds.
  This representation makes the forecast move with a constant shift of the
  entire history. A change in the forecast representation has a larger
  effect here than switching between the attention functions.

![Three forecast representations by lead time](by_lead.png)

The [forecast examples](forecasts.png) show seed 11 and the first, middle
and last eligible test origins, chosen in advance. The [primary scores](scores.png)
show individual seeds for direct level prediction. In the [learning curves](learning.png),
all 40 level runs selected their best checkpoint in epochs 1–4 out of 50.
Training error continued to fall while validation error rose, consistent
with overfitting. The [centering comparison](centering.png) and [paired
table](centering.csv) isolate the change in representation within a seed.

## What repeated on seven additional seeds?

We revisited two equal-length tasks because at least one polynomial beat
the matched ridge model in all three initial seeds. Both tasks used
centering, one observation per token and peak learning rate 0.001.
The [replication table](replication.csv) reports the initial seeds
separately from the seven added seeds. The [sensitivity table](sensitivity.csv)
holds the initial seeds fixed for changes in length, patching and learning rate.

| Test MSE | 96 → 96 initial | 96 → 96 added | 336 → 336 initial | 336 → 336 added |
|---|---:|---:|---:|---:|
| Linear ridge | 0.06083 | 0.06083 | 0.10017 | 0.10017 |
| Softmax | 0.06089 | 0.05853 | 0.12905 | 0.10535 |
| Unnormalized exponential | 0.05829 | 0.05968 | 0.10178 | 0.09551 |
| Static polynomial | 0.05787 | 0.05776 | 0.08631 | 0.10118 |
| Query polynomial | 0.05762 | 0.05884 | 0.09513 | 0.09816 |

**The clearest positive result for the static polynomial was 96 → 96.**
It beat the matched ridge model in all ten seeds, softmax in seven and
the exponential in eight. The ten-seed mean was 0.05780, about 5% below
ridge with the same 96-hour history. Softmax also beat ridge in all seven
additional seeds. Ridge with 336 hours of history reached 0.05795 on
these same 96-hour targets, nearly matching the shorter static model.

At 336 → 336 the early static polynomial advantage was unstable.
It beat ridge in five of seven added seeds but had slightly higher
mean error in that group. The exponential had the lowest mean on those
seven seeds. Across all ten, static, query and exponential were close
at 0.09672, 0.09725 and 0.09739 respectively.

## Scope and interpretation

There are 608 training runs, four baseline runs and one frozen-checkpoint
evaluation. The first three seeds motivated the ten-seed panel. The 120 validation-best
checkpoints for that panel were fixed before evaluating the final 3,020
hours of ETTh1 and the standard test interval of ETTh2. One evaluation
run, `r16a11dcd7e36`, verified each checkpoint hash and reproduced all
120 benchmark MSEs within 1.5 × 10⁻⁹ before measuring the additional
forecasts. No additional fitting or target-station scaling was used.

The later period and ETTh2 scores cover only the fixed panel above.
We did not evaluate the validation-selected eight-hour patch models on
those two periods. The standard test set informed follow-up design.
Its 2,785 rolling origins
share many targets. Seed variation measures training variability on one
fixed history, and adjacent blocks may remain correlated. The experiment
tests supervised forecasting plus transfer to a related station. Neither
the number of seeds nor the number of origins establishes broad
generalization across time series.

**Open question.** Does the static polynomial's small gain at 96 → 96
repeat on independent series when softmax, unnormalized exponential
and ridge have the same history and the neural models have equal
tuning budgets?

## Regeneration

Use the locked Transformer environment from the repository root. The
[per-run table](summary.csv) distinguishes validation-best and terminal
validation errors. Test scores always use validation-best checkpoints.
[Grouped scores](grouped.csv) preserve the sample counts and [paired
comparisons](paired.csv) subtract each control from the polynomial at
matched settings. Negative differences favor the polynomial. Each run
and its role appear explicitly in [the selection](selection.yaml).

```bash
scaffolds/transformer/.venv/bin/python -m results.exploratory.etth1.plot
scaffolds/transformer/.venv/bin/python -m results.exploratory.etth1.centering
scaffolds/transformer/.venv/bin/python -m results.exploratory.etth1.temporal
scaffolds/transformer/.venv/bin/python -m results.exploratory.etth1.grid
```

Figures also have a PDF version with the same stem. Regeneration uses
committed measurements and requires no dataset, GPU or checkpoint.
