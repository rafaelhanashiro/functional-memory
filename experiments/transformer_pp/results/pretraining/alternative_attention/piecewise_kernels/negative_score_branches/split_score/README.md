# Negative-score branches

Opened 2026-11-23. Does a degree-eight query kernel need its own weights for negative scores? Each run keeps its kernel
`k` for `s >= 0`, its learned value at zero included, and replaces it for `s < 0`, with `u = -s`. Two kernels take the
branches: the direct query polynomial `p_t` (three runs, requested 2026-11-24) and the query SoS `h_t` (five runs),
both with tanh query coefficients and W decay at `d_K` 64, 15 layers of width 896, 7,570 updates and seed 42, each
from its control's exact initial parameters. Methods and launch:
[query SoS](../../../../../../README.md#query-sos-with-separate-negative-score-branches),
[query polynomial](../../../../../../README.md#query-polynomial-with-negative-score-branches-at-key-width-64). Home cluster: Kennel.

## Runs

Validation-best perplexity; exp reaches 14.257 (`r6a76e7fbde45`).

| Branch for `s < 0` | Query polynomial `p_t` | Query SoS `h_t` |
| --- | ---: | ---: |
| none (control) | 14.323 `r25fffc16c2f3` | 14.196 `reeefbcc19abf` |
| `exp(s) k(s)` | 14.258 `r0d95b6ee7e66` | 14.196 `r2772a578f438` |
| `exp(s) k(0)` | 14.201 `r19c58fc28b21` | 14.202 `r1c5a4f7eec48` |
| `k(0)/D(u)`, positive quartic | 14.222 `rdd7def8722ca` | 14.197 `r09a659e750af` |
| `k(0)/D(u)`, SoS quartic |  | 14.965 `r8232fb2003bf` |
| `k(0)/D(u)`, unrestricted quartic |  | numerical failure at update 2,136 `r789a0220b8d8` |
| `exp(s) k(s)` on every score | 14.118 `rdb8deaab4c91` | 14.089 `r6525664e6696` |

`D(u) = 1 + sum_(r<=4) c_r u^r/r!` with softplus (positive) or raw (unrestricted) coefficients, or
`(epsilon + (1 + a u + b u^2)^2 + (c u + d u^2)^2)/(1 + epsilon)` (SoS, `epsilon = 1e-4`); its coefficients are
generated per query and head, and each starts at the Taylor polynomial of `e^u`, with a unit intercept.

## Findings

- **For the direct polynomial a negative branch helps:** `exp(s) p_t(0)` ends −0.85% against its
  control and −0.39% against exp; `exp(s) p_t(s)` and the positive quartic end −0.45%
  and −0.70% against the control.
- **For the SoS core the three branches with positive weights change nothing**, within 0.04% of the control:
  `h_t >= 0` already.
- **The SoS denominator costs +5.42%, and unrestricted coefficients fail** at update
  2,136, where `D` can cross zero.
- **Exp of every score beats every branch on both kernels** (14.118 against 14.201,
  14.089 against 14.196): the prefactor's gain comes from positive scores too.

## Limits

- One seed per run; margins under about 0.5% are within seed noise.
- The branch runs use the blocked backend's causal strips and the max-abs head RMSNorm prescale; their controls and
  the whole-range runs compute the same functions with other kernels.
- Hardware: B200s and B300s.

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/results/pretraining/alternative_attention/piecewise_kernels/negative_score_branches/split_score
```
