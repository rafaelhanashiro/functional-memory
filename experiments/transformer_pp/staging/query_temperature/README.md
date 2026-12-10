# Query-dependent temperature at Q/K width 64

Opened 2026-12-07. Does a query-dependent temperature help polynomial attention? Each run adds QK RMSNorm's per-token
query scale (`model.qk_norm_token_scale: cosine`) to a degree-eight Mosaic kernel: after RMSNorm and its gains, and
before RoPE, each query is multiplied by `exp(gamma_h + a_h cos(w_h, x_t))`, with `x_t` the attention input, so every
score in query t's row takes a per-token, per-head temperature between `e^(gamma_h - |a_h|)` and `e^(gamma_h + |a_h|)`.
The amplitude `a_h` starts at zero, so each run starts at its control's model; AdamW decays the direction `w_h` alone.
Six kernels train this way: static and tanh-query `e^s h(z)`, `z = softplus(s)`, at twice the recipe's rate; `h(z)`
without the exp prefactor, static and query, at twice the rate with the head scales starting at 2; and the static and
query direct polynomials at the recipe's rate. Everything else, seed 42 and the 7,570-update schedule of the 15-layer
width-896 shape, is the control's. Methods and launch:
[query-dependent temperature](../../README.md#query-dependent-temperature-at-key-width-64). Home cluster: ORCD.

## Runs

Validation perplexity, best with terminal in parentheses; every best read from a record is at update 7,500.

| # | Kernel, m = 8 | Rate | Head scale starts at | Without the token scale | With it | Change |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | Static `e^s h(z)` | 2x | 1 | 14.053 (14.057) `r5373bdd75d07` | numerical failure at update 3,962 `r414a5cec9cef` | |
| 2 | Tanh query `e^s h_t(z)`, W decay | 2x | 1 | 14.001 (14.009) `r39d0469cc122` | 14.021 (14.027) `r863e2d890568` | +0.14% |
| 3 | Static `h(z)` | 2x | 2 | 14.126 `r95e8d1e6374f`\* | 14.057 (14.064) `r22f47442a482` | −0.49% |
| 4 | Tanh query `h_t(z)`, W decay | 2x | 2 | 14.087 `r6de407844e3a`\* | 14.077 (14.083) `r429be5b94855` | −0.07% |
| 5 | Static direct, raw scores | 1x | 1 | 14.294 (14.299) `r9c69dd7cfc8d` | 14.311 (14.315) `r79751bcd40fb` | +0.11% |
| 6 | Tanh query direct, W decay | 1x | 1 | 14.323 (14.328) `r25fffc16c2f3` | 14.273 (14.278) `rf9362e573e4f` | −0.35% |

\* Kennel runs on branches not yet on origin; their perplexities are the Plan page's temperature sweep, not read
from their records (Limits).

## Findings

- **Where both sides trained, the token scale moves validation perplexity by at most 0.49%, either way.** It helps
  three kernels: static `h(z)` by 0.49% (14.057 against 14.126) and query `h_t(z)` by 0.07% (14.077 against 14.087),
  both against Kennel controls (Limits), and the query direct polynomial by 0.35% (14.273 against 14.323). It costs
  static direct 0.11% (14.311 against 14.294) and query `e^s h_t(z)` 0.14% (14.021 against 14.001).
- **Static `e^s h(z)` at double the rate failed numerically at update 3,962.** The forward loss was NaN. On the
  update before, at a finite loss, the attention-output RMS of layers 11 and 12 had already overflowed FP32. Its
  largest validation score was still rising, 26.4 at update 3,500 (layer 12), while its partner's peaked at 21.9 at
  update 2,000 and was 20.2 at 3,500; its largest amplitude `|a_h|` grew steadily, to 3.34 at update 3,500 (a token's
  query scaled by up to `e^3.34`, about 28 times its head's base). Until then it tracked its partner: 16.796 against
  16.775 at update 3,500 (+0.12%).
- **The token scale raised the exp-prefactor kernels' scores.** Query `e^s h_t(z)`'s largest validation score peaked
  at 26.7 at update 1,400 and ended at 21.9, against its partner's peak of 17.6 and end of 15.0, and it finished. The direct
  polynomials' stayed near their partners' (static peak 35.1 against 37.3, query 24.2 against 22.8). Runs 3 and 4,
  without the prefactor and with head scales starting at 2, reached larger scores than the rest: static `h(z)`'s rose to the end, to
  382.0 at update 7,570 (layer 12), and query `h_t(z)`'s peaked at 98.6 at update 7,000. Their controls' are not on
  origin to compare.
- **The amplitudes ended between 1.75 and 3.80** (largest `|a_h|` over layers and heads): 3.80 for static `h(z)`, 2.67
  for query `e^s h_t(z)`, 2.22 for static direct, 1.93 for query direct and 1.75 for query `h_t(z)`. In each static and
  query pair the static kernel's was the larger: 3.80 against 1.75 for `h(z)`, 2.22 against 1.93 for the direct
  polynomials, and 3.34 against 2.32 for `e^s h(z)` at update 3,500, run 1's last validation.

## Limits

- One seed per run, so differences this small (0.07–0.49%) are not separated from seed variation.
- The controls of 3 and 4 (head scales starting at 2, no token scale) trained on Kennel on branches not yet on origin
  (`ag/temperature-sweep`, `ag/static-sos-sp-hs2`); their recipes have not been compared with these runs', and their
  perplexities come from the Plan page.
- Partners 1, 5 and 6 trained on Kennel (a B200, an H100 PCIe and a B300) and partner 2 on an ORCD H100, with the plain
  head-RMS arithmetic for 5 and 6; these runs use the max-abs prescale on ORCD H100s. Both are the same functions.
- Run 1's failure record is taken after the update and is NaN throughout, so it does not show which score overflowed.

## Open

- Was run 1's failure the exp prefactor's FP32 overflow? Mosaic computes `e^s` unshifted, so a score above about 65
  overflows its row; the token scale can raise a row's scores by up to `e^|a_h|`, and `a_h` is neither bounded nor
  decayed. Run 3, static `h(z)` without the prefactor, grew a larger amplitude (3.80) and scores (382.0) and finished.
  Run 1's pre-update state at update 3,962 is retained; replaying that update with per-layer score maxima would show
  it.
- Suggested home: Pretraining / Polynomial / QK norm, beside [plain_qk](../../results/pretraining/polynomial/qk_norm/plain_qk/README.md),
  or with the Kennel temperature sweep's head-scale results once they are placed.

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/staging/query_temperature
```
