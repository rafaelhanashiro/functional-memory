# Learned polynomials

Opened 2026-12-06. What weight w(s) does each fully trained model apply to its attention scores,
layer by layer and head by head? The site's Learned polynomials page draws any layer and head.

## Runs and method

Capture `r5d15ce761c96` ([study README](../../../../README.md#learned-weight-captures)) records
every layer's queries, keys and weight coefficients on one held-out sequence: validation row 0
(2,048 tokens), which no model trained on. It also replays the two coefficient-oracle fits, which
this page leaves out. Capture `r0a61af7a5cbf` adds the static degree-4 model on the same sequence,
on an A6000 with the blocked reference backend (the same function as its Mosaic kernel; its
validation NLL replays within 4.5e-5). The [selection](selection.yaml) pins both captures and these
models, each at its validation-best checkpoint:

| Model | Run | Best PPL |
| --- | --- | ---: |
| Static, degree 4 | `r4339a245820e` | 14.767 |
| Fixed Taylor, degree 4 | `r816ab0fbe119` | 14.722 |
| Query, degree 4 | `r2b22f2ff6461` | 14.774 |
| Query SoS, degree 4, W decay | `r016b914d927a` | 14.642 |
| e^s h(z), query SoS core 4, W decay | `r3729a38fe9bf` | 14.060 |
| Static, degree 8 | `r9c69dd7cfc8d` | 14.294 |
| Query, degree 8, W decay | `r25fffc16c2f3` | 14.323 |
| Query SoS, degree 8, W decay | `reeefbcc19abf` | 14.196 |
| e^s h(z), query SoS core 8, W decay | `raeaa47865867` | 14.067 |
| Fixed Taylor, degree 8 | `ra7ee8a4b2544` | 14.218 |
| Exp | `r6a76e7fbde45` | 14.257 |

z = softplus(s) throughout.

- Scores are s = q.k / sqrt(d_K) over every causal pair.
- Each model's function is drawn over its own 5–95% score range.
- Each function is divided by its RMS over the scores in that range. Where coefficients
  depend on the query, each query's function is normalized on its own, since head RMSNorm
  ignores a positive scale per query.
- Query-dependent models show their mean and 10–90% band across query positions.

## Findings

Medians over the 210 layer-head pairs. "Dips" counts pairs whose mean weight goes below zero
in range; "Increasing" counts pairs whose mean weight rises over the whole range; "Band" is
the mean 10–90% width, in RMS units. "Rate" is β of the exponential C e^(βs) closest to the
mean weight, and "Moved" the share of attention weight over the in-range scores that this
exponential would move (total variation).

| Model | Score range | Dips | Lowest mean weight | Increasing | Band | Rate | Moved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static, degree 4 | −4.72 to 3.90 | 97% | −0.50 | 19% | | 0.92 | 5.8% |
| Fixed Taylor | −5.26 to 7.92 | 0% | 0.01 | 1% | | 0.57 | 8.3% |
| Query, degree 4 | −4.22 to 3.25 | 96% | −0.29 | 19% | 0.32 | 0.92 | 6.5% |
| SoS, degree 4 | −3.23 to 2.54 | 0% | 0.07 | 4% | 0.29 | 0.85 | 13.9% |
| e^s h(z), degree 4 | −2.07 to 3.73 | 0% | 0.00 | 100% | 0.14 | 1.64 | 0.8% |
| Static, degree 8 | −3.87 to 4.97 | 79% | −0.05 | 82% | | 0.99 | 1.4% |
| Query, degree 8 | −3.69 to 4.44 | 50% | −0.00 | 48% | 0.25 | 0.98 | 3.0% |
| SoS, degree 8 | −3.24 to 3.99 | 0% | 0.04 | 12% | 0.32 | 0.92 | 2.8% |
| e^s h(z), degree 8 | −1.87 to 3.11 | 0% | 0.00 | 100% | 0.16 | 1.75 | 1.2% |
| Fixed Taylor, degree 8 | −3.67 to 6.35 | 0% | 0.00 | 20% | | 0.95 | 1.3% |
| Exp | −3.15 to 5.82 | 0% | 0.00 | 100% | | 1.00 | 0.0% |

- **The degree-8 polynomials stay at e^s.** Their closest exponentials have rate 0.92–0.99 and
  move 1.4–3.0% of the weight, as close as fixed Taylor at degree 8 (0.95, 1.3%), where the
  learned ones start. Below about s = −1 they level off into a floor instead of decaying.
- **At degree 4 the learned polynomials are less exponential.** Static and query go negative at
  low scores (97% and 96% of pairs). SoS cannot, but its floor makes it the least exponential model: 13.9% of
  the weight would move.
- **e^s h(z) is exponential at both degrees, with a steeper rate.** It rises everywhere,
  moves 0.8–1.2% of the weight, and has rate 1.6–1.8 over scores about 5–6 wide, against 9
  for exp. It also varies least across queries (band 0.14–0.16), and its core degree does not
  change its perplexity (14.060 at 4, 14.067 at 8).

## Limits

- One sequence: ranges, bands and histograms describe its scores only.
- Nothing is drawn beyond each model's 95% score quantile, where the exponential weights
  put much of their mass, nor fitted there.
- The models are separate runs, so each has its own scores.
- The e^s h(z) runs use the recipe's learning rate. The degree-8 core's 2× rate sibling
  `r39d0469cc122` (14.001) lives on ORCD. `r3729a38fe9bf` trained on a B200 and replays on the
  capture's H100 within 4.6e-6 NLL.

## Regeneration

From the repository root, on Kennel, where the capture's archives are:

```bash
PYTHONPATH=. scaffolds/transformer/.venv/bin/python experiments/transformer_pp/results/diagnostics/learning_dynamics/learned_polynomials/learned_polynomials.py measure --run experiments/transformer_pp/runs/r5d15ce761c96
python3 site/data/learned_polynomials.py
```

After a new measurement, pin its SHA256 under `diagnostics.learned_weights` in the selection
and run `python -m scaffolds.records refresh` on this folder.
