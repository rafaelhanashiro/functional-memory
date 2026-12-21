# Does exponential attention benefit from a query-dependent sum of squares?

Opened 2026-12-20 · Exploratory

The [Electricity study](../../../experiments/electricity/README.md) asks whether
a model trained on hourly loads from 241 customers can forecast 96 hours for
unseen customers. Here the question is whether the [Transformer++ attention
weight](../../../experiments/transformer_pp/results/pretraining/parametrizations/prefactors/exp_prefactor_core_degree/README.md)
improves those forecasts over matched polynomial and exponential attention,
and how the full forecaster compares with native FLA Gated DeltaNet (GDN).

## Runs and comparisons

For a scaled dot product \(s\), let \(z=\operatorname{softplus}(s)\). A head
with normalized input \(h\) uses the unnormalized weight

\[
w_h(s)=e^s\left[U_h(z)^2+V_h(z)^2\right].
\]

The degree \(m\) refers to the sum of squares (SoS). The factors \(U_h\)
and \(V_h\) have degrees \(m/2\) and \(m/2-1\), giving \(m+1\) coefficients
in total. The degree pairs are (2, 1) for the degree-4 core and (4, 3)
for the degree-8 core. The head learns query-dependent tanh coefficients
for both factors and applies RMSNorm after aggregating the values.
The direct-coefficient polynomial controls allow signed
weights on the raw score. Moving to SoS also changes the polynomial input
and adds the exponential prefactor, so this comparison measures their
combined effect.

The [selection](selection.yaml) includes 540 SoS runs and 900 controls.
Each variant spans three sizes (0.87M, 6.9M and 23M), direct forecasts
and corrections to fixed ridge forecasts, one, two and four heads and
five seeds (11, 23, 37, 53 and 71). All use 10,000 updates with 64 windows
per batch and supervise all 42 patches of eight hours. The fixed peak
learning rates are 0.001, 0.0001 and 0.0001 in order of increasing size.

| Day input | SoS | Direct-coefficient controls | Exponential controls |
| --- | --- | --- | --- |
| None | `sos4_base`, `sos8_base` | `poly4_base`, `poly8_base` | `exp_base` |
| Final query | `sos4_query`, `sos8_query` | `poly4_query`, `poly8_query` | `exp_query` |
| Final query and coefficients or temperature | `sos4_coeff`, `sos8_coeff` | `poly4_coeff`, `poly8_coeff` | `exp_temp` |

The last two rows recompute the final block for each forecast day. They
share keys, values and learned parameters across days. [GDN](../electricity_linear/README.md)
has no forecast-day input. Its comparisons match approximate parameter
budgets, head counts, updates, seeds and forecast modes. Architecture,
training implementation, precision and cost can differ. Some small
residual controls used a [slightly different floating-point ridge fit](../electricity_degree_eight/README.md)
under the same fitting recipe.

## Findings

All 540 SoS runs finished 10,000 updates. The clearest pattern depends on
the forecast mode. At 23M, SoS had lower direct-forecast error than GDN in
all six settings. When the model corrected a ridge forecast, GDN had lower
error in all 18 settings across the three sizes. SoS had lower error than
matched exponential attention in only six of 36 settings.

The table shows mean standardized test MSE. Each row gives equal weight to
the two degrees and three day inputs, then averages over head counts and
seeds. Exponential controls repeat across degrees and GDN repeats across
all six settings. Bold marks the lowest observed mean in each row.

| Forecast | Size | SoS | Original polynomial | Exponential | GDN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.87M | 0.124838 | 0.124595 | **0.123375** | 0.124327 |
| Direct | 6.9M | 0.119797 | 0.120258 | **0.119667** | 0.121593 |
| Direct | 23M | 0.117914 | 0.117995 | **0.117335** | 0.121536 |
| Ridge residual | 0.87M | 0.117874 | 0.117332 | 0.117562 | **0.116484** |
| Ridge residual | 6.9M | 0.117693 | 0.117093 | 0.117151 | **0.115937** |
| Ridge residual | 23M | 0.117092 | 0.116695 | 0.117179 | **0.115524** |

## Uncertainty and interpretation

The primary score averages 3,600 test windows from 40 unseen customers
with 336 hours of history. Each run uses the earliest checkpoint with
minimum validation MSE. The [pooled comparisons](pooled.csv) average the
three head counts within each seed. The [per-head results](heads.csv)
show them separately. Both tables give the run IDs, MSE for each forecast
day, and counts of seeds and customers with lower error.

For each comparison, 10,000 bootstrap draws resample the five seeds and
40 customers independently, applying the same draws to both models. The
test period stays fixed. The last column below counts individual 95%
intervals for MSE differences that exclude zero in favor of the first model.

| Comparison | Lower MSE | Individual interval favors first model |
| --- | ---: | ---: |
| SoS vs. exponential | 6/36 | 0/36 |
| SoS vs. original polynomial | 11/36 | 1/36 |
| SoS vs. GDN, direct, 0.87M | 3/6 | 0/6 |
| SoS vs. GDN, direct, 6.9M | 6/6 | 1/6 |
| SoS vs. GDN, direct, 23M | 6/6 | 5/6 |
| GDN vs. SoS, ridge residual | 18/18 | 9/18 |
| SoS degree 4 vs. degree 8 | 12/18 | 1/18 |

The comparisons share runs and customers. A supplementary check uses the
same draws across all 150 pooled contrasts, including the degree and
forecast-day ablations. For each draw we take the largest absolute
deviation from the observed MSE difference across contrasts, after
dividing each deviation by its bootstrap standard error. The 95th
percentile is 3.714. Adding and subtracting that multiple of each standard
error gives [simultaneous 95% intervals](simultaneous.csv). **All 150
include zero.** These data leave the individual effects uncertain.
The simultaneous adjustment covers only the pooled MSE differences.

[Mean effects](aggregate.csv) compare equally weighted means over the
specified settings. Negative values favor the first model. These exploratory
percentage intervals use the paired bootstrap without a multiple-comparison
adjustment.

- At 23M, direct SoS reduced MSE by 2.98% relative to GDN (95% interval
  for the change from −4.97% to −1.13%). Across all sizes, direct SoS had
  0.60% higher MSE than exponential attention (+0.04% to +1.25%).
- At 6.9M, direct degree-4 SoS without a day input beat its matched
  exponential control in all five seed averages. The change was −0.58%
  (−1.21% to +0.02%) after accounting for customer and seed variation.
- Adding the day to the query reduced MSE by 0.39% on average
  (−0.65% to −0.16%). Also supplying it to the coefficients changed
  MSE by −0.15% (−0.35% to +0.04%). Degree 8 changed MSE by +0.16%
  relative to degree 4 (−0.05% to +0.35%).

The open question is whether the 23M direct-forecast advantage over GDN
replicates on a separate test period or dataset. This comparison uses one
customer split and one fixed learning rate per size.

## Regeneration

From the repository root, use the study environment. The commands check
the existing selection and regenerate the four tables from committed
records without loading checkpoint weights.

```bash
py=scaffolds/transformer/.venv/bin/python
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
"$py" -m results.exploratory.electricity_sos.report
"$py" -m results.exploratory.electricity_sos.inference
```
