# Exp of the raw score in front of the softplus-input SoS core at Q/K width 4

Opened 2026-11-24. At `d_K` 4 the softplus prefactor `z h_t(z)`, `z = softplus(s)`, with a degree-sixteen query SoS
core, ties exp at the recipe's learning rate and leads exp's best by 1.9% at four times
([learning_rate](../../learning_rate/README.md)). Does exp of the raw score,
`e^s h_t(z)`, serve as well as that prefactor at one, two and four times the recipe's rate? Each run is its
`z h_t(z)` control's recipe with `e^s` in place of the extra `z` (total degree sixteen), on the row-power shifted
fused kernel ([methods and launch](../../../../../../README.md#exponential-prefactor-on-softplus-query-sos-at-key-width-four)).
Home cluster: Kennel.

## Runs

Validation perplexity, best with terminal in parentheses.

| Kernel, core 16 | Recipe's rate | Double rate | Four times |
| --- | ---: | ---: | ---: |
| `e^s h_t(z)` | 19.101 (19.114) `r84d89a108626` | 18.617 (18.626) `r7dc85aaf9bda` | 18.273 (18.292) `r8609e3605f85` |
| `z h_t(z)` | 19.192 (19.197) `r2e7f5617fdf2` | 18.637 (18.647) `rd5cc0aec9712` | **18.203** (18.210) `rdc43b5c9d2d0` |
| exp | 19.190 (19.201) `r2739c80cc032` | 18.667 (18.679) `rcc51ed9dbca8` | 18.904 (18.925) `r1ff405fe0926` |
| `e^s h_t(z)` against `z h_t(z)` | −0.47% | −0.10% | +0.39% |
| `e^s h_t(z)` against exp | −0.47% | −0.27% | −3.34% |

exp is best at three times the rate: 18.553 (18.565), `r57fa34df51d2`.

## Findings

- **`e^s h_t(z)` is below exp at every rate tried:** by 0.47% and 0.27% at one and two times the rate, and at four
  times by 1.51% against exp's best. At the recipe's rate it is the one kernel tried at `d_K` 4 below exp, where
  `z h_t(z)` ties it (+0.01%).
- **It ties the softplus prefactor:** 0.47% ahead at the recipe's rate, level at double and 0.39% behind at four
  times. Both kernels are best at four times.

## Limits

- One seed per run; every gap above but the 1.51% against exp's best is within one seed's noise.
- Rates a factor of two apart; three and eight times were not run for this kernel.
- Hardware: the three runs trained on B300s (the recipe's rate across 12 attempts, double across 17), the controls
  on B200s and B300s.

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/results/pretraining/polynomial/dk_scaling/dk4/narrow_exp_prefactor_sos
```
