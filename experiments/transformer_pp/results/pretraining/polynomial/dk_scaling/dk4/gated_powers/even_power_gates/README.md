# Positive even-power gates at Q/K width 4

Opened 2026-11-21. At `d_K` 4, can a query-dependent positive mixture of powers of the score, with a sigmoid gate on
each power, retrieve keys as well as exp? For a query token `t` and key `i` the weight is
`sum_r g_r(x_t) s_ti^r`, `g_r(x_t) = sigmoid(u_r^T unit(x_t) + beta_r)`, with `x_t` the attention block's residual
before its RMSNorm at unit L2 norm; the projections start at a small Gaussian draw with weight decay 0.1, the gate
biases at zero ("half") or at `logit(1/r!)` ("Taylor"). The QK score is the study's RMSNorm score with its learned
per-head scale; the cosine score unit-normalizes the rotated queries and keys and drops the scale. Four extensions
follow the even powers 2–8: a separately gated exponential `g_exp(x_t) e^s` added to them, the even powers up to
16 with that exponential, odd powers restored with the cosine score, and gate learning rates scaled by order.
Every run uses unnormalized attention with max-abs head RMSNorm, RoPE, seed 42 and 7,570 updates. Methods and launch:
[even powers](../../../../../../../README.md#sigmoid-coefficients-on-even-powers-at-key-width-four),
[gated exponential at degree 16](../../../../../../../README.md#degree-sixteen-even-powers-with-a-gated-exponential) and
[at degree 8](../../../../../../../README.md#degree-eight-even-powers-with-a-gated-exponential),
[gate learning rates](../../../../../../../README.md#gate-learning-rates-by-order-for-the-cosine-even-gate-run),
[odd powers](../../../../../../../README.md#all-positive-orders-with-sigmoid-coefficients-and-cosine-scores-at-key-width-four). Home cluster: Kennel.

## Runs

Validation perplexity, best with terminal in parentheses; exp `r2739c80cc032` reaches 19.190 (19.201).

| Weight | Score, gate start | Run | Best (terminal) | vs exp |
| --- | --- | --- | ---: | ---: |
| Even powers 2–8 | QK, half | `r4ec7b748d430` | 21.178 (21.184) | +10.4% |
| Even powers 2–8 | QK, Taylor | `r2bb06d5ee682` | 24.798 (24.817) | +29.2% |
| Even powers 2–8 | cosine, half | `rf1185ae8a89c` | 23.933 (23.936) | +24.7% |
| Even powers 2–8 + gated exp | QK, half | `rc766a892ce73` | 20.732 (20.732) | +8.0% |
| Even powers 2–8 + gated exp | QK, Taylor | `r6490cdf696da` | **19.710** (19.719) | +2.7% |
| Even powers 2–8 + gated exp | cosine, half | `r0404d6d81446` | 23.063 (23.067) | +20.2% |
| Even powers 2–16 + gated exp | QK, half | `r9047be7f01c3` | 20.635 (20.644) | +7.5% |
| Even powers 2–16 + gated exp | QK, Taylor | `r2572a21e0362` | 19.724 (19.732) | +2.8% |
| Even powers 2–16 + gated exp | cosine, half | `rd77e8919453a` | 22.731 (22.736) | +18.4% |
| Powers 1–8 | cosine, half | `ra2bc8265713e` | 22.067 (22.079) | +15.0% |
| Powers 1–16 | cosine, half | `r1bf9c0ad2046` | 22.183 (22.202) | +15.6% |
| Even powers 2–8, gate rates `2/r` | cosine, half | `r4546c6fbc1a8` | 24.438 (24.438) | +27.3% |
| Even powers 2–8, gate rates `r/2` | cosine, half | `ra3e8edca7d94` | 24.591 (24.591) | +28.1% |

## Findings

- **No positive gated mixture reaches exp.** The best, even powers 2–8 with the gated exponential and Taylor-started
  gates, trails it by 2.7% (19.710); it is still ahead of the raw-score polynomials at `d_K` 4 (query `p_t(s)` 19.925,
  static `p(s)` 19.994).
- **The gated exponential helps every variant**, most where the powers alone do worst: Taylor-started gates go from
  24.798 to 19.710 (−20.5%), half-started QK gates from 21.178 to 20.732 (−2.1%), cosine from 23.933 to 23.063 (−3.6%).
- **Powers 10–16 add little:** with the gated exponential, degree sixteen ends within 0.5% of degree eight for the
  QK score (20.635 against 20.732, 19.724 against 19.710) and 1.4% below it for the cosine score.
- **The unscaled cosine score costs 13% against the QK score** (23.933 against 21.178, both half-started); restoring
  the odd powers recovers 7.8% of it (22.067), and degree sixteen adds nothing (22.183).
- **Scaling the gates' learning rates by order hurts either way:** `2/r` +2.1% and `r/2` +2.7% against one rate.

## Limits

- One seed per run, at the recipe's learning rate.
- Each degree-sixteen run against its degree-eight partner changes the highest power; each run with the exponential
  against its control adds the exponential's gate as well.
- Hardware: B300s, the Taylor-started even-power run and two degree-sixteen runs on B200s.

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/results/pretraining/polynomial/dk_scaling/dk4/gated_powers/even_power_gates
```
