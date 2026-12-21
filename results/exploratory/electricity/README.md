# Training a shared electricity forecaster at every patch

Opened 2026-12-14 · Exploratory

Does predicting from every causal patch improve a four-day forecast on
unseen customers? Does the answer depend on polynomial attention?

**Main finding.** With 241 training customers, every-patch supervision
helped all four attention mechanisms and made the models much more
robust to short histories. With just eight training customers it hurt
14-day forecasts in every replicated group. The query polynomial did
not show a repeatable advantage over softmax or exponential attention.
The strongest evidence for choosing a training objective comes from
paired tests at the intended history length.

At 6.9M and 23M parameters, increasing the degree from four to eight
helped most with final-patch supervision. With every-patch training
there was no consistent gain at either size. See the [degree comparison](#does-degree-eight-help-at-69m-and-23m).

**New Electricity runs use [split-specific variance](#split-variance-pilot).**
The other comparisons on this page use the original calibration protocol.
Their scores are on a different scale.

## Split-variance pilot

Opened 2026-12-21 · [Five runs](selection_split_variance.yaml) · [Full scores](split_variance.csv) · [Protocol](../../../experiments/electricity/README.md#default-for-new-electricity-runs)

Can we weight each customer by their own fluctuations throughout training,
validation and testing, with the same scoring rule for direct forecasts and
ridge corrections? All five jobs completed. All four neural runs passed
checkpoint replay and selected update 1,000 over update 500 on validation.

Training divides squared errors by each customer's variance over the full
training period. Validation and test each use the variance of the exact
targets scored for that customer. Neither denominator is an input to the
forecaster. Test sMSE averages the resulting ratios over customers, so it
equals the mean of their individual $1-R^2$ values. Lower is better.
Each forecast uses 336 hours to predict 96 hours, with 90 test forecasts
per customer. T183 had zero demand throughout the test period. Its
standardized score is undefined, so the [CSV](split_variance.csv) reports
its raw MSE separately.

| Forecast | Unseen customers (40) | Seen customers (240) |
| --- | ---: | ---: |
| Repeat last week | 0.22506 | 0.24270 |
| Ridge | 0.14636 | 0.16275 |
| Exponential, direct | 0.15767 | 0.17792 |
| Degree-4 SoS, direct | 0.15467 | 0.17347 |
| Ridge + degree-8 SoS with day conditioning | 0.14727 | 0.16205 |
| Ridge + native FLA Gated DeltaNet | 0.14364 | 0.15867 |

Gated DeltaNet correcting ridge had the lowest observed error for both
groups. Standalone ridge selected a penalty of 0.001 on validation. The two
correction models used identical ridge weights with a fixed penalty of
0.0001. The neural runs used the smallest shape, two heads and seed 11 for
1,000 updates of 64 randomly sampled windows. This pilot checks the training
and scoring pipeline. A reliable ranking needs replicated runs at the full
budget with matched forecast modes and conditioning. The customer groups
also differ, so their scores cannot isolate the effect of seeing a customer
during training.

Regenerate the table from the repository root.

```bash
OPENBLAS_NUM_THREADS=1 scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity.split_variance
```

## Main comparison

One model per run learns from 241 customers without customer IDs. All
models receive 14 days of history in 42 eight-hour patches. The final
position always predicts the next 96 hours. With dense supervision the
other 41 positions also predict the 96 hours immediately after their own
patch. At test time only the last forecast is used. Each test customer
has 90 disjoint target windows in 2014. The 40 customers used for model
selection and the 40 test customers have no overlap with training or each
other. [Methods and launch commands](../../../experiments/electricity/README.md)
give the splits, causal normalization and optimizer settings.

Mean standardized MSE on **40 unseen customers** with 336 hours of history.
Lower is better. Each rate is selected on validation within its own
attention type and objective. The last column counts customers with lower
MSE under dense supervision, averaging over the three seeds first.

| Attention | Final patch | Every patch | Change | Customers improved |
| --- | ---: | ---: | ---: | ---: |
| Softmax | 0.13596 | 0.12422 | −8.64% | 37/40 |
| Unnormalized exponential | 0.13795 | 0.12712 | −7.86% | 37/40 |
| Static polynomial | 0.13370 | 0.12797 | −4.28% | 34/40 |
| Query-dependent polynomial | 0.13260 | 0.12860 | −3.02% | 34/40 |

The degree-four query model led the neural models with final-only
training in these three seeds. The lead disappeared with six fresh seeds.
Softmax led with every-patch training in both comparisons. Ridge scored
**0.11822**, ahead of all four primary neural models. Repeating the
previous week scored 0.17651, the previous day 0.24764 and the last
reading 1.49131.

![Final and every-patch forecasts at three history lengths](forecast.png)

Small dots on the left show individual seeds. The same color indicates
the same attention on the right. Shortening the input at evaluation
exposes a large weakness of final-only training. With just four days
of history, the query model's MSE fell from 0.47453 to 0.15472 with
every-patch training. Ridge fit separately at this length scored 0.15669.

![Validation MSE against millions of input patches](learning.png)

The validation curves use the selected rates. Shading spans the three
seeds. Each run draws 640,000 windows, or 26.88 million input patches.
The pool contains 3,539,808 hourly training readings, and many windows
overlap. Each window has 42 times as many supervised positions under
dense training. Their 96-hour targets overlap as well. An input patch
counts as one transformer position. This measures processed inputs and
does not establish an equivalent number of independent language tokens.

## Are varied history lengths enough?

On six fresh seeds, compare scoring one final patch, one uniformly
sampled patch per example, and every patch. The latter two have the
same expected loss for a given window. The random control reveals the
effect of fewer supervised positions at the same number of updates.

| Attention | 14 days, final | Random | Every | 4 days, final | Random | Every |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Softmax | 0.13444 | 0.14567 | 0.12490 | 0.54080 | 0.16772 | 0.15147 |
| Unnormalized exponential | 0.13842 | 0.14711 | 0.12624 | 0.40415 | 0.17199 | 0.15207 |
| Static polynomial | 0.13698 | 0.14723 | 0.12845 | 0.66980 | 0.17263 | 0.15342 |
| Query-dependent polynomial | 0.13631 | 0.14598 | 0.12659 | 0.52871 | 0.17083 | 0.15241 |

Exposing the model to short histories explains much of its robustness
at four days. At 14 days the random control performed worse than the
final-only model on average for each attention type. Every-patch
training won against both alternatives on all six seeds for each
attention type. The query model gained 7.13% over final-only training
and 13.28% over one random patch. Its error was 1.35% higher than
softmax and 0.28% higher than unnormalized exponential. The query model
beat exponential on three seeds and 20 of 40 customers. That split
gives little evidence of a distinct polynomial advantage here.

## How many customers does training need?

We first trained on nested sets of 8, 32, 128 and 241 customers.
The first 32-customer set suggested dense supervision might already
help at that size. Repeating on six more disjoint training groups
changed that conclusion. Each group uses its first eight customers
for the smaller comparison. The same validation and test customers
apply to every group.

![Paired effects across seven groups](customer_groups.png)

Each circle represents one training group. Diamonds compare the
equal-weight means over groups. Negative changes favor every-patch
training. With a full 14-day history the query polynomial's error
**increased by 7.71%** for eight customers and **3.10%** for 32.
It increased in seven of seven and six of seven groups, respectively.
Softmax also worsened, by 9.69% and 2.76%. With four days of history,
both models improved in every group. The query model gained 52.91%
and 61.90%. See [all groups](customer_groups.csv).

With 128 training customers, the query model's 14-day MSE fell from
0.1393 to 0.1340 under dense supervision. Only one group of 128 was
tested. These comparisons vary customer diversity, unique observations
and repeated exposure together. They cannot identify a precise threshold.

## Patch length and polynomial degree

With 241 customers, the small query model's 14-day MSE changed as follows.
All windows span the same hours. The number of transformer positions and
the computation per update change with patch length.

| Hours per patch | Input positions | Final patch | Every patch |
| ---: | ---: | ---: | ---: |
| 4 | 84 | 0.13892 | 0.12832 |
| 8 | 42 | 0.13260 | 0.12860 |
| 24 | 14 | 0.12443 | 0.12388 |

Daily patches almost eliminated the gap at the full history length.
At four days they still benefited from every-patch training, moving from
0.1731 to 0.1528. These data have a daily cycle, and daily patches also
reduce sequence length. The comparison cannot separate those effects.

At eight hours per patch and every-patch supervision, degrees 2, 4
and 8 gave query MSEs of 0.12858, 0.12860 and 0.12960. For static
coefficients the corresponding scores were 0.13067, 0.12797 and
0.12650. Higher degree helped static attention in this comparison.
It did not improve the query model.

## Why larger models needed a change

With the original input projection, 24 of the 48 eight-layer runs
failed. The failures cover both rates and both objectives for all three
unnormalized mechanisms. Seed 23 failed at the pilot and seed 37 at
update two. Seed 11 and all softmax runs completed. [Failures](failures.csv)
lists each stopping point. An incomplete seed or rate excludes the
entire affected model and objective from rate selection.

Both failing batches contained an exactly constant first patch.
Centering maps such a patch to zero. In a CPU replay of seed 23 with
the query model, the initial loss was finite but a gradient reached
about 7 × 10²³. Squaring it overflowed the FP32 norm calculation.
Changing just one reading in the diagnostic copy of that flat patch
gave a norm of 0.82. Leaving the data intact and appending a constant
one to every patch gave 0.72. This gives the input projection a
nonzero learned offset at initialization. It introduces no future
information. The [probe](probe.py) reproduces this check on the archived
data. No diagnostic perturbation enters a training run.

We repeated the full paired grid with this extra coordinate at each
size, using degree four for the polynomials. All 144 runs finished.
The table reports three-seed mean standardized MSE with every-patch
supervision at 14 days.

| Layers × width | Parameters | Softmax | Exponential | Static | Query |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 × 128 | 0.87M | 0.12126 | 0.12391 | 0.12509 | 0.12530 |
| 8 × 256 | 6.9M | 0.11886 | 0.11878 | 0.12077 | 0.11944 |
| 12 × 384 | 23M | 0.11683 | 0.11474 | 0.11596 | 0.11670 |

![Scaling and fresh-seed comparison](scaling.png)

The dotted line marks ridge. Circles in the right panel show the
additional seeds and diamonds show their means. For each attention
type the original three seeds selected a peak rate of 0.0001 at the
largest size. The additional seeds use this fixed setting.

### Seven fresh seeds

The largest models have 23.06M to 23.20M parameters. Each row uses the
same seven new seeds and the same test customers as before. The last
column counts seeds with lower error than ridge (0.11822).

| Attention | MSE | Seed SD | Change from ridge | Wins |
| --- | ---: | ---: | ---: | ---: |
| Softmax | 0.11665 | 0.00190 | −1.33% | 5/7 |
| Unnormalized exponential | 0.11653 | 0.00141 | −1.43% | 6/7 |
| Static polynomial | 0.11739 | 0.00074 | −0.70% | 7/7 |
| Query-dependent polynomial | 0.11831 | 0.00130 | +0.07% | 4/7 |

The initial advantage over ridge shrank. All four paired resampling
intervals against ridge include zero. The query polynomial had 1.42%
higher average error than softmax (interval −0.32% to +3.12%) and
1.52% higher than exponential (+0.08% to +2.99%). It beat exponential
on one seed and six customers. The two point estimates for exponential
and softmax differed by 0.10%. These intervals are descriptive and
have no correction for the many exploratory comparisons.

### Extending training to 40,000 updates

At the largest size, four times the training budget gave little additional
benefit on the original three seeds. Differences are relative to 10,000
updates with the same constant coordinate, objective and peak rate.

| Attention | MSE at 10k | MSE at 40k | Change | Mean validation-best step at 40k |
| --- | ---: | ---: | ---: | ---: |
| Softmax | 0.11683 | 0.11625 | −0.50% | 12,000 |
| Unnormalized exponential | 0.11474 | 0.11477 | +0.02% | 25,667 |
| Static polynomial | 0.11596 | 0.11657 | +0.53% | 15,333 |
| Query-dependent polynomial | 0.11670 | 0.11652 | −0.15% | 18,000 |

All four paired resampling intervals include zero. The longer schedules
use 1,000-step validation intervals instead of 500 and restart from the
same initialization. The test scores use validation-selected checkpoints.
Terminal validation metrics are recorded separately.

## Does degree eight help at 6.9M and 23M?

We changed only the polynomial degree in each of 62 paired recipes.
The extra coefficients add parameters, especially in the query model.
All runs use the constant input coordinate, 241 training customers and
10,000 updates. We chose the rate separately for each row and degree
on the original three seeds. Validation always selected 0.0001.
The seven additional seeds at 23M use every-patch supervision and
a fixed peak rate of 0.0001.

Mean standardized MSE for a 96-hour forecast from 336 hours of history
on the same 40 unseen customers. The last column counts seeds where
degree eight had lower error than degree four.

| Size | Coefficients | Supervision | Degree 4 | Degree 8 | Change | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 6.9M | Static | Final | 0.12878 | 0.12536 | −2.65% | 3/3 |
| 6.9M | Query | Final | 0.12764 | 0.12707 | −0.45% | 2/3 |
| 6.9M | Static | Every | 0.12077 | 0.11974 | −0.85% | 2/3 |
| 6.9M | Query | Every | 0.11944 | 0.11877 | −0.56% | 2/3 |
| 23M | Static | Final | 0.12160 | 0.12036 | −1.02% | 2/3 |
| 23M | Query | Final | 0.12545 | 0.12119 | −3.40% | 2/3 |
| 23M | Static | Every | 0.11596 | 0.11755 | +1.37% | 0/3 |
| 23M | Query | Every | 0.11670 | 0.11710 | +0.34% | 1/3 |
| 23M | Static | Every, additional seeds | 0.11739 | 0.11811 | +0.62% | 3/7 |
| 23M | Query | Every, additional seeds | 0.11831 | 0.11768 | −0.53% | 5/7 |

![Paired changes in error at the two larger sizes](degree.png)

Dots show relative changes in mean error. Lines span the middle 95%
of paired resamples of seeds and customers. The shaded row uses the
seven additional seeds. Negative values favor degree eight.

At **6.9M**, the strongest gain was for static coefficients with
final-patch training. It held for all three seeds and 39 of 40 customers
(−2.65%, interval −4.42% to −1.20%). Even so, the degree-four static
model trained at every patch scored better than this degree-eight
final-patch model. With every-patch training, the two degree-eight gains
were under 1% and both intervals included zero. The query model at
0.11877 was effectively tied with exponential at 0.11878 and softmax
at 0.11886.

At **23M**, degree eight reduced final-patch error for both coefficient
types. The query model gained 3.40% on average and improved for 39 of
40 customers, but one seed worsened and the interval included zero
(−6.20% to +0.75%). The static gain also varied across seeds.

The query model's small every-patch change switched signs
between the original and additional seeds. On the seven additional
seeds it improved on degree four by 0.53% (interval −1.77% to +0.79%),
while the static model worsened by 0.62% (−0.40% to +1.83%). The
degree-eight means were both above exponential (0.11653) and softmax
(0.11665). These results give little reason to increase degree for
every-patch training. The extra seeds assess training randomness on a
single customer split and calendar year.

## Transfer

At 14 days, mean zero-shot MSE on ETTh1 / ETTh2 oil temperature in the
six-seed replication was 0.05844 / 0.14595 for the every-patch query
model, 0.06028 / 0.14157 for every-patch softmax and 0.06084 / 0.13403
for ridge. The final-only query model scored 0.05735 / 0.13891.
The gain from dense supervision on electricity does not carry over
consistently to these two individual temperature series.

## Interpretation and reproducibility

This report selects 1,062 neural runs and one baseline job from the
[run index](../../../experiments/electricity/runs.csv). There are
1,038 complete neural runs and 24 numerical failures. The completed
models processed 29.30 billion input patches in 10.74 million optimizer
updates across all comparisons. Each training run used one A100,
RTX A6000, B200 or B300 on Kennel. Allocation totaled 38.77 GPU-hours
including pilots, evaluation, failures and resumptions. Resuming a
preempted run preserves its ID.

The four-day forecast always has 96 hourly outputs, including when
patch length or history length changes.

The [selection](selection.yaml) pins the input files and exact run IDs.
[Validation](validation.csv) lists the tested rates, mean minimum
and terminal validation error, mean selected step and seeds' run IDs.
[Scores](summary.csv) reports standardized MSE, sample SD across seeds,
standardized MAE and MASE with a daily period for each test panel.
[Paired comparisons](paired.csv) give differences across matched seeds
and customers on the primary panel. A negative change favors the named
model over its control. The 2.5th and 97.5th percentiles come from
10,000 paired resamples, sampling seeds and customers independently and
keeping their Cartesian product. These intervals describe sensitivity
to the observed seeds and customers, conditional on rate selection.
The panels share calendar times and one random customer split.
Neither adjacent forecast hours nor overlapping temperature windows
are treated as independent replicates.

Regenerate from the repository root with the locked transformer environment.

```bash
scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity.plot
```

The optional initial-gradient check also needs the source data.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 scaffolds/transformer/.venv/bin/python -m results.exploratory.electricity.probe /data/cl/u/rafah/home/datasets
```

**Open decision.** Keep this exploratory until an independent dataset
tests whether the interaction between training diversity and dense
supervision holds beyond these electricity customers.
