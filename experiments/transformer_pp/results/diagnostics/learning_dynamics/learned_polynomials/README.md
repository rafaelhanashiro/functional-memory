# Learned polynomials

Opened 2026-12-06. What weight w(s) does each model apply to its attention scores, layer by
layer and head by head? The site's Learned polynomials page draws any layer and head.

## Runs and method

Capture `r64581228969d` ([study README](../../../../README.md#learned-weight-captures)) records
every layer's queries, keys and weight coefficients on the first fitting sequence (2,048
tokens). The [selection](selection.yaml) pins it and these models:

| Model | Run | Best PPL |
| --- | --- | ---: |
| Static fit, degree 4 | `rceea84f19f6b` on frozen static `r4339a245820e` | |
| Free fit, degree 4 | `rda6029c3286f` on frozen fixed Taylor `r816ab0fbe119` | |
| Fixed Taylor, degree 4 | `r816ab0fbe119` | 14.722 |
| Query, degree 4 | `r2b22f2ff6461` | 14.774 |
| Static, degree 8 | `r9c69dd7cfc8d` | 14.294 |
| Query, degree 8, W decay | `r25fffc16c2f3` | 14.323 |
| Query SoS, degree 8, W decay | `reeefbcc19abf` | 14.196 |
| Exp | `r6a76e7fbde45` | 14.257 |
| e^s h(z), z = softplus(s), query SoS core 8, W decay | `raeaa47865867` | 14.067 |

- Scores are s = q.k / sqrt(d_K) over every causal pair.
- Each model's function is drawn over its own 5–95% score range.
- Each function is divided by its RMS over the scores in that range. Where coefficients
  depend on the query, each query's function is normalized on its own, since head RMSNorm
  ignores a positive scale per query.
- Query-dependent models show their mean and 10–90% band across query positions.

## Findings

Medians over the 210 layer-head pairs. "Dips" counts pairs whose mean weight goes below zero
in range; "Increasing" counts pairs whose mean weight rises over the whole range; "Band" is
the mean 10–90% width, in RMS units.

| Model | Score range | Dips | Lowest mean weight | Increasing | Band |
| --- | --- | ---: | ---: | ---: | ---: |
| Static fit | −4.70 to 3.90 | 98% | −0.60 | 14% | |
| Free fit | −5.66 to 7.39 | 32% | 0.00 | 2% | 1.09 |
| Fixed Taylor | −5.26 to 7.92 | 0% | 0.01 | 1% | |
| Query, degree 4 | −4.22 to 3.25 | 96% | −0.29 | 19% | 0.32 |
| Static, degree 8 | −3.87 to 4.97 | 79% | −0.05 | 82% | |
| Query, degree 8 | −3.69 to 4.44 | 50% | −0.00 | 48% | 0.25 |
| SoS, degree 8 | −3.24 to 3.99 | 0% | 0.04 | 12% | 0.32 |
| Exp | −3.15 to 5.82 | 0% | 0.00 | 100% | |
| e^s h(z) | −1.87 to 3.11 | 0% | 0.00 | 100% | 0.16 |

- **The learned degree-4 polynomials go negative at low scores.** The static fit's mean dips
  in 98% of pairs and the query model's in 96%. At degree 8 the dips nearly vanish, and SoS
  is nonnegative by construction.
- **Only the exponential weights rise everywhere.** Static degree 8 mostly rises (82%); SoS
  rarely does (12%): its weight has a minimum inside the score range.
- **The best model, e^s h(z), has the narrowest scores and the least query dependence.** Its
  range is about 5 wide, against 9 for exp and 7–9 for the other degree-8 models. Its band is
  0.16, against 0.25–0.32 for the query models.

## Limits

- One sequence: ranges, bands and histograms describe its scores only.
- Nothing is drawn beyond each model's 95% score quantile, where the exponential weights
  put much of their mass.
- The fits are coefficient tables on frozen models. The trained models are separate runs,
  so their scores differ.
- e^s h(z) is the run at the recipe's learning rate. Its 2× rate sibling `r39d0469cc122`
  (14.001) lives on ORCD.

## Regeneration

From the repository root, on Kennel, where the capture's archives are:

```bash
PYTHONPATH=. scaffolds/transformer/.venv/bin/python experiments/transformer_pp/results/diagnostics/learning_dynamics/learned_polynomials/learned_polynomials.py measure --run experiments/transformer_pp/runs/r64581228969d
python3 site/data/learned_polynomials.py
```

After a new measurement, pin its SHA256 under `diagnostics.learned_weights` in the selection
and run `python -m scaffolds.records refresh` on this folder.
