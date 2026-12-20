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

## Analysis and open question

Results are pending. The open decision is whether any consistent gain
warrants replication on a different split or dataset.

`pooled.csv` averages head counts equally within each seed. `heads.csv`
reports each head count separately. At each scale and forecast mode the
tables compare each SoS model with the three controls above, degree 8 with
degree 4, and the incremental effect of each forecast-day input. A negative
difference or percentage favors the model in the first column of the pair.
Each row lists all run IDs. A numerical failure leaves the comparison
incomplete and identifies the failed run and stopping step.

The primary score is standardized test MSE on 3,600 windows from 40 unseen
customers with 336 hours of history. The earliest checkpoint with minimum
validation MSE determines the forecast. Rows report mean MSE and 24-hour
day averages for both models, paired differences and seed and customer
win counts. The 95% intervals for the overall MSE differences use 10,000
paired bootstrap draws over seeds and customers. Comparisons share runs and
the intervals have no correction for multiple comparisons.

## Regeneration

After allocation, `--select` creates the initial pinned selection once.
After every run reaches a scientific outcome, refresh the pins and generate
the tables from the worktree root.

```bash
py=scaffolds/transformer/.venv/bin/python
"$py" -m scaffolds.records refresh results/exploratory/electricity_sos
OPENBLAS_NUM_THREADS=1 "$py" -m results.exploratory.electricity_sos.report
```
