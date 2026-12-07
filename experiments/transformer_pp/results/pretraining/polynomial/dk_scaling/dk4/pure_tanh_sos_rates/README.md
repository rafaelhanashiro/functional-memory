# Pure tanh SoS factors at higher learning rates, Q/K width 4

Opened 2026-11-23. With pure tanh square factors, the degree-sixteen SoS core `z h_t(z)`, `z = softplus(s)`
(`r70e98e1944d5`), trails its affine counterpart by 1.0% at the recipe's rate
([pure_tanh_prefactors](../pure_tanh_prefactors/README.md)). At double
and four times the rate, where the affine core does better, does it catch up, under the softplus prefactor or exp of
the raw score, and does it need its raw-input L2 coefficient normalization? Each run is `r70e98e1944d5`'s recipe with
the peak and floor rates scaled together; the four-times runs also change the prefactor (`e^s h_t(z)`: exp of the
raw score, total degree sixteen) or the coefficient input (the affine runs' post-RMSNorm activation, no L2). Methods
and launch: [double rate](../../../../../../README.md#pure-tanh-square-factors-for-z-h_tz-at-key-width-four),
[four times](../../../../../../README.md#prefactors-and-the-plain-coefficient-input-for-the-pure-tanh-sos-core-at-key-width-four).
Home cluster: Kennel.

## Runs

Validation perplexity, best with terminal in parentheses. Every affine run takes the post-RMSNorm input.

| Weight, core 16 | Rate | Pure tanh, raw input at unit L2 | Pure tanh, post-RMSNorm input | Affine |
| --- | --- | ---: | ---: | ---: |
| `z h_t(z)` | recipe's | 19.385 (19.388) `r70e98e1944d5` | | 19.192 (19.197) `r2e7f5617fdf2` |
| `z h_t(z)` | double | 18.738 (18.744) `r772cbbc3a0d9` | | 18.637 (18.647) `rd5cc0aec9712` |
| `z h_t(z)` | four times | 18.470 (18.487) `rab2bd658a26f` | 18.906 (18.921) `re92a9fc818e5` | **18.203** (18.210) `rdc43b5c9d2d0` |
| `e^s h_t(z)` | four times | 18.332 (18.347) `r7d5720ce44c8` | 19.067 (19.077) `rdd3a1dfc453f` | 18.273 (18.292) `r8609e3605f85` |

exp reaches 19.190 at the recipe's rate (`r2739c80cc032`), 18.667 at double (`rcc51ed9dbca8`) and its best, 18.553,
at three times (`r57fa34df51d2`).

## Findings

- **The L2-normalized raw input matters at four times the rate.** Without it pure tanh factors lose 2.3%
  (`z h_t(z)`, 18.906 against 18.470) and 3.9% (`e^s h_t(z)`, 19.067 against 18.332), and both fall behind exp's best.
- **With it both prefactors beat exp's best at four times:** `e^s h_t(z)` by 1.19%, `z h_t(z)` by 0.45% (within one
  seed's noise).
- **Pure tanh factors still trail the affine ones at every rate:** `z h_t(z)` by 1.0%, 0.54% and 1.47% at one, two and
  four times, `e^s h_t(z)` by 0.32% at four times.
- **Like the affine core, the pure tanh core is best at four times** of the three rates tried.

## Limits

- One seed per run; gaps under about 0.6–0.7% are within one seed's noise.
- Rates a factor of two apart; three, five and eight times were not run with pure tanh factors.
- The affine runs take the post-RMSNorm input, so comparing with them changes the coefficient input as well as the
  generator.
- Hardware: B200s and B300s across preemptions (one to six attempts each).

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/results/pretraining/polynomial/dk_scaling/dk4/pure_tanh_sos_rates
```
