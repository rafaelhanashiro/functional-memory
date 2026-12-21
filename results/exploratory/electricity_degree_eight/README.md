# Does increasing polynomial degree to eight improve Electricity forecasts?

Opened 2026-12-17 · Exploratory

Does degree eight help when the query or the coefficients depend on the
forecast day? Does the answer change with scale, supervision, training
data or training budget?

## Findings

These scores use the original calibration protocol.
Degree eight lowered mean test MSE in all nine direct comparisons
with degree four. Each comparison averages one, two and four heads and
five paired seeds. Only one improvement had a paired 95% interval entirely
below zero. No improvement over matched exponential attention did
so after averaging over heads.

### Where degree mattered

The [matched degree comparisons](modern.csv) give percent changes in
standardized test MSE on 40 unseen customers. Negative values favor
degree eight. All three variants below use query-dependent coefficients.
In the last layer, the day can change the query alone or both the query
and the polynomial coefficients.

| Forecast | Day dependence | 0.87M | 6.9M | 23M |
| --- | --- | ---: | ---: | ---: |
| Direct | None | −1.03% | −0.58% | −0.62% |
| Direct | Query | −0.15% | −0.10% | −1.30% |
| Direct | Query and coefficients | −0.14% | −0.74% | −0.28% |

At **23M with day-dependent queries**, direct MSE fell from 0.118723
to 0.117176. The paired difference was −0.001547 (95% interval
[−0.002779, −0.000329]). All five seeds and 37 of 40 customers favored
degree eight. The mean fell on each forecast day.

Within degree eight, providing the day to the coefficients as well as
the query lowered MSE at 6.9M (0.120417 to 0.119504) and raised it at
0.87M and 23M.

### Comparisons with other models

The [matched baselines](baselines.csv) show a difference between
improving on degree four and leading the full comparison. The lowest
mean direct MSE was exponential attention with day-dependent temperature
at 0.87M and 6.9M, and ordinary exponential attention at 23M.

| Scale | Lowest mean MSE | Lowest degree-eight MSE |
| --- | ---: | ---: |
| 0.87M | 0.122516 | 0.123815 (day query) |
| 6.9M | 0.119399 | 0.119504 (day coefficients) |
| 23M | 0.117111 | 0.117176 (day query) |

These minima describe the observed test means across variants. We use the
matched comparisons to assess differences between mechanisms.

### Earlier ablations

The [earlier settings](original.csv) include 136 complete comparisons
with degree four and eight with degree two. Degree eight won 77 of the
136 degree-four comparisons. Nine intervals favored degree eight and
five favored degree four. The rows share data and some runs.

- **Customers.** Training on different customer subsets split the
  degree-four comparisons evenly, 36 wins each.
- **Supervision.** In the six-seed replication, degree eight improved
  every-patch training in four of four comparisons, versus two of four
  each for final-patch and random-patch training. Static attention at a
  peak rate of 0.001 improved by 2.25% with every-patch supervision,
  from 0.128446 to 0.125556, across all six seeds.
- **Patch length.** Four-hour patches at a peak rate of 0.001 favored
  degree eight in all four settings. With 24-hour patches the split was
  four wins each over both rates.
- **Training duration.** At 23M with six heads and 40,000 updates,
  static attention improved by 0.70% (0.116573 to 0.115758) and the
  query polynomial worsened by 1.68% (0.116525 to 0.118488). Both
  intervals included zero.

### Coverage and numerical failures

Of 558 new runs, 542 completed training. All 174 new head-count and
forecast-day runs completed. Among the
384 earlier ablations, 368 completed and 16 failed numerically.

| Scale | Completed | Numerical failures | Total new |
| --- | ---: | ---: | ---: |
| 0.87M | 414 | 0 | 414 |
| 6.9M | 62 | 16 | 78 |
| 23M | 66 | 0 | 66 |

All 16 failures reproduced the [earlier instability](../electricity/README.md#why-larger-models-needed-a-change)
in eight-layer models without the constant patch input. Both static
and query-dependent attention failed at both rates and both supervision
objectives. Seed 23 failed the pilot and seed 37 failed at update two,
eight runs each. The eight seed-11 runs completed, as did all 24 matched
degree-eight runs with the constant. Eight three-seed comparison rows
are marked incomplete and have no MSE estimate.

**Open decision.** The clearest candidate for replication is the 23M model
with day-dependent queries. Check whether the benefit persists on an
independent time period before choosing degree eight as a default.

## Paired comparisons

The [study](../../../experiments/electricity/README.md#complete-the-degree-eight-comparisons)
has 770 earlier learned-polynomial runs at degrees one, two and four.
The [selection](selection.yaml) maps each to a degree-eight run with
the same scientific settings. Several controls can share a target.
Of 644 distinct targets, 86 were already complete and 558 were new.

| Comparison | Degree-eight settings | Already complete | New |
| --- | ---: | ---: | ---: |
| Static coefficients | 45 | 3 | 42 |
| Query-dependent coefficients | 45 | 3 | 42 |
| Day-dependent queries | 45 | 0 | 45 |
| Day-dependent queries and coefficients | 45 | 0 | 45 |
| Earlier settings outside those four groups | 464 | 80 | 384 |

Each of the first four groups crosses three sizes, one, two or four
heads and five seeds. Each model
forecasts 96 hours from 336 hours of history. The six reused runs have
eight layers of width 256, four heads, direct prediction and seeds 11,
23 and 37. They support the primary MSE comparison and separate averages
by lead and by customer. They lack joint customer-by-day errors.

The earlier experiments also vary the positions supervised, the number
and identity of training customers, patch length, constant input,
learning rate and training duration. Matched comparisons use the same
rate for both degrees. The [earlier study](../electricity/README.md)
also reports results after selecting rates on validation data.

## Metrics and uncertainty

We report standardized MSE on the unseen-customer panel with 336 hours
of history. We evaluated the earliest checkpoint with minimum validation
MSE. All differences subtract the control from degree eight. Percentages
use the control mean as the denominator. Each head count and seed has
equal weight in the pooled comparisons.

The report writes three tables. `modern.csv` compares degrees at each
size, both per head count and pooled. `original.csv`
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

From the repository root, regenerate the three tables from the pinned
inputs. The report checks their hashes before reading any scores.

```bash
py=scaffolds/transformer/.venv/bin/python
OPENBLAS_NUM_THREADS=1 "$py" -m results.exploratory.electricity_degree_eight.report
```
