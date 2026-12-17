# Does increasing polynomial degree to eight improve Electricity forecasts?

Opened 2026-12-17 · Exploratory

Does degree eight help when the model learns a correction to ridge or
conditions its final attention layer on the forecast day? Does the answer
change with scale, supervision, training data or training budget?

## Paired comparisons

The [study](../../../experiments/electricity/README.md#complete-the-degree-eight-comparisons)
has 1,040 earlier learned-polynomial runs at degrees one, two and four.
The [selection](selection.yaml) maps each to a degree-eight run with
the same scientific settings. Several controls can share a target.
Of 824 distinct targets, 86 were already complete and 738 require training.

| Comparison | Degree-eight settings | Already complete | New |
| --- | ---: | ---: | ---: |
| Static coefficients | 90 | 3 | 87 |
| Query-dependent coefficients | 90 | 3 | 87 |
| Day-dependent queries | 90 | 0 | 90 |
| Day-dependent coefficients | 90 | 0 | 90 |
| Earlier settings outside those four groups | 464 | 80 | 384 |

Each of the first four groups crosses three sizes, one, two or four
heads, direct or ridge-residual prediction and five seeds. Each model
forecasts 96 hours from 336 hours of history. The six reused runs have
eight layers of width 256, four heads, direct prediction and seeds 11,
23 and 37. They support the primary MSE comparison and separate averages
by lead and by customer. They lack joint customer-by-day errors.

The ridge recipe is the same throughout. The new runs use Haswell
OpenBLAS dispatch, as do the larger controls. All 45 small degree-four
residual controls and 44 of the 45 small exponential residual controls
used the SkylakeX fit. Recomputing both fits with the same 640,000
training windows reproduced their recorded hashes. Only 50 of 1,354,752
FP32 weights differed, by at most 7.46 × 10⁻⁹. The corresponding
comparisons include this floating-point difference.

The earlier experiments also vary the positions supervised, the number
and identity of training customers, patch length, constant input,
learning rate and training duration. Matched comparisons use the same
rate for both degrees. The [earlier study](../electricity/README.md)
also reports results after selecting rates on validation data.
The original eight-layer comparison without a constant input includes
16 lower-degree numerical failures. Keep those outcomes visible and
withhold comparisons that lack a complete set of pairs.

## Outcome and open decision

The primary outcome is standardized MSE for unseen customers on the
336-hour panel, using the earliest checkpoint with minimum validation
MSE. Compare direct and ridge-residual forecasts separately. Report
degree eight minus the matched control, so negative differences favor
degree eight. For the head-count comparison, give equal weight to each
head count and seed. The experimental question remains open until
training and evaluation finish.

The report writes three tables. `modern.csv` compares degrees at each
size and forecast mode, both per head count and pooled. `original.csv`
keeps the older experimental groups separate. `baselines.csv` pairs
day-independent models with the exponential, fixed linear and native FLA
GDN controls from the [linear selection](../electricity_linear/selection.yaml).
It pairs day-dependent queries with exponential day-dependent queries
and day-dependent coefficients with exponential day-dependent temperature
using the [small](../electricity_horizon/selection.yaml) and
[larger](../electricity_horizon/selection_scaled.yaml) horizon selections.
GDN uses its own matched-size architecture and training implementation.

The 95% intervals use 10,000 paired bootstrap draws over training seeds
and unseen customers, averaging across head counts first for pooled
comparisons. They describe variation on this holdout period. They do
not account for the number of comparisons or variation across periods.
The four daily differences average the 24 lead errors for each forecast day.

## Regeneration

After the last task has left Slurm, pin the new measurements and
regenerate the comparisons from the repository root.

```bash
py=scaffolds/transformer/.venv/bin/python
"$py" -m scaffolds.records refresh results/exploratory/electricity_degree_eight
"$py" -m results.exploratory.electricity_degree_eight.report
```
