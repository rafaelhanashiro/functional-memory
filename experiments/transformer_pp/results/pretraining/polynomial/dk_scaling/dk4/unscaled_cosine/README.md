# Unscaled cosine scores at Q/K width 4

Opened 2026-11-23. How much do exp and the polynomials at `d_K` 4 depend on the learned score scale? Each run is its
QK RMSNorm partner with the rotated queries and keys unit-normalized (`qk_norm_type: rms_norm_cosine`) and no learned
head multiplier, so every score is a cosine in [−1, 1]; every other setting, seed 42 and the 7,570-update schedule
are the partner's. Methods and launch: [the polynomials](../../../../../../README.md#unscaled-cosine-for-affine-tanh-query-polynomials-at-key-width-four),
[exp](../../../../../../README.md#exponential-on-the-unscaled-cosine-score-at-key-width-four). Home cluster: Kennel.

## Runs

Validation perplexity, best with terminal in parentheses.

| Kernel | Learned score scale (partner) | Unscaled cosine | Change |
| --- | ---: | ---: | ---: |
| exp | 19.190 (19.201) `r2739c80cc032` | 35.034 (35.045) `r15f803273258` | +82.6% |
| Query `p_t(s)`, `m` = 8 | 19.925 (19.939) `rd5e3ec5a4f02` | 23.703 (23.703) `r46c9b99d3338` | +19.0% |
| SoS + softplus prefactor `z h(z)`, core 8 | 19.463 (19.471) `rabfbab32a594` | **23.298** (23.299) `r1571399b4f27` | +19.7% |

## Findings

- **Every kernel loses without the learned scale, exp by far the most** (+83% against +19–20% for the polynomials):
  on a cosine its weights lie between `e^−1` and `e`, so it cannot sharpen attention; learned polynomial coefficients
  can still scale the weights.
- **On cosine scores both polynomials beat exp** by 32–34% (23.703 and 23.298 against 35.034).

## Limits

- One seed per run, at the recipe's learning rate.
- The query partner predates the max-abs head RMSNorm prescale (the same function); the cosine runs use it.
- Hardware: the polynomials on B200s, exp on a B300.

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/results/pretraining/polynomial/dk_scaling/dk4/unscaled_cosine
```
