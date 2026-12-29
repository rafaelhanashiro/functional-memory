# Static SoS under exp of the raw score (Transformer++)

Opened 2026-12-01.

**Question.** Does the static sum of squares, one learned polynomial per head for every query, keep the query SoS's
lead over exp under exp of the raw score, the best prefactor at `d_K` 64? Each run is a query `e^s h_t(z)` recipe,
`z = softplus(s)`, with the degree-eight core `raeaa47865867` or the degree-twelve core `r99fe75016666`, with the
static relative-Taylor factors in place of the query generator and head RMSNorm's max-abs prescale, at the recipe's
learning rate and double ([methods and launch](../../../../../README.md#static-sos-under-exp-of-the-raw-score)). The
[static SoS comparison](../static_sos/README.md) holds the static kernels
without this prefactor.

Validation-best perplexity, terminal in parentheses, every run at update 7,500:

| Core | Static, recipe's rate | Query, recipe's rate | Static, double | Query, double |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 14.141 (14.147) `ra27313ba785a` | 14.067 (14.069) `raeaa47865867` | 14.053 (14.057) `r5373bdd75d07` | 14.001 (14.009) `r39d0469cc122` |
| 12 | 14.091 (14.098) `r7d2dd27b3efb` | 14.086 (14.089) `r99fe75016666` | **14.038** (14.045) `r78b0c2ad4a69` | 14.035 (14.040) `rafbba8d1794f` |

Exp: 14.257 (14.262) `r6a76e7fbde45` at the recipe's rate and 14.212 (14.215) `r19dfa87cb7ed` at double. The
degree-eight core fixed at the Taylor coefficients, `e^s T_8(z)` with nothing learned, reached 14.087 (14.092)
`rce7dc15d62e0` at double.

| Static against | Core 8, recipe's rate | Core 8, double | Core 12, recipe's rate | Core 12, double |
| --- | ---: | ---: | ---: | ---: |
| query at the same core and rate | +0.53% | +0.37% | +0.04% | +0.02% |
| exp at the same rate | −0.81% | −1.12% | −1.16% | −1.22% |
| static `z h(z)` at the recipe's rate (`ra3bffee9a528`, `r28a991faed4f`) | −0.05% | | −0.21% | |

- **Static `e^s h(z)` beats exp at every core and rate**, by 0.81–1.22% at the same rate; its best, 14.038 (core
  12, double), is 1.22% below exp's best (14.212, double).
- **Input dependence adds little, and nothing with the degree-twelve core**: static trails query by 0.53% and 0.37%
  with the degree-eight core and ties it with the degree-twelve core (+0.04%, +0.02%).
- **Double the rate helps static as it helps query**: −0.62% with the degree-eight core and
  −0.38% with the degree-twelve core.
- **A fixed Taylor core keeps most of the gain over exp**: at double the rate `e^s T_8(z)` is 0.88% below exp,
  against 1.12% for static and 1.48% for query with the degree-eight core, so learning the core adds 0.24% (static)
  and 0.61% (query).
- **At the recipe's rate the exp prefactor ties the softplus input prefactor for static SoS**: 14.141 and 14.091
  against static `z h(z)`'s 14.148 and 14.121.

## Limits

- One seed per run, so differences under 0.6–0.7% (seed noise at `d_K` 64) are not resolved, among them every
  static–query gap.
- The degree-eight query run at double trained on ORCD's H100s; every static run trained on a Kennel B200, as did
  the degree-twelve query runs (the degree-eight query run at the recipe's rate on an H100).
- The static runs take head RMSNorm's max-abs prescale, which the degree-eight query run at the recipe's rate
  predates (the same function). The degree-twelve static run at the recipe's rate resumed after a preemption at
  update 1,212.
- The fixed Taylor core trained only at double the rate, on a Kennel B200.

## Open question

None; the decision is where to place the topic.

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/results/pretraining/parametrizations/prefactors/static_exp_prefactor_sos
```
