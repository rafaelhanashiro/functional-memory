# Plain scaled dot-product attention at Q/K width 64

Opened 2026-12-06. Is QK normalization a good idea? Each run is a completed QK-norm partner's recipe without QK
normalization: no RMSNorm on queries and keys, no learned Q/K channel gains and no learned per-head score scale, so a
score is `<RoPE(q), RoPE(k)> / sqrt(d_K)`. Four kernels train this way at the partner's learning rate and at double;
every other setting, seed 42 and the 7,570-update schedule of the 15-layer width-896 shape are the partner's, and the
initial arrays are the partner's but the three QK-norm arrays, bit for bit. Methods and launch:
[plain scaled dot-product attention](../../../../../README.md#plain-scaled-dot-product-attention-at-key-width-64). Home cluster:
ORCD.

## Runs

Validation perplexity, best with terminal in parentheses; every best is at update 7,500.

| Kernel | Rate | QK norm | Plain scores | Change |
| --- | --- | ---: | ---: | ---: |
| exp | 1x | 14.257 (14.262) `r6a76e7fbde45` | 14.924 (14.930) `re79937fe4773` | +4.68% |
| exp | 2x | 14.212 (14.215) `r19dfa87cb7ed` | 14.964 (14.971) `rb2291a64bd75` | +5.29% |
| Static, m = 8 | 1x | 14.294 (14.299) `r9c69dd7cfc8d` | 14.913 (14.919) `r31455b1aff9b` | +4.33% |
| Static, m = 8 | 2x | no run | 14.827 (14.835) `r5c251173cc80` | |
| Tanh query, m = 8, W decay | 1x | 14.323 (14.328) `r25fffc16c2f3` | 14.904 (14.911) `r95245f5f58ce` | +4.06% |
| Tanh query, m = 8, W decay | 2x | 14.742 (14.748) `r90776a5d4175` | 14.949 (14.954) `rd177a4600b08` | +1.40% |
| `e^s h_t(z)`, core 8 | 1x | 14.067 (14.069) `raeaa47865867` | numerical failure at update 273 `rb5bb8108531a` | |
| `e^s h_t(z)`, core 8 | 2x | 14.001 (14.009) `r39d0469cc122` | numerical failure at update 265 `re3780dce6dd6` | |

## Findings

- **QK normalization helps every kernel that trained.** At the recipe's rate the plain runs trail their partners by
  4.1–4.7% (query +4.06%, static +4.33%, exp +4.68%), and exp trails by 5.29% at double. Taking each kernel's better
  rate on both sides, the gap is 3.7–5.0%: exp 14.924 against 14.212, static 14.827 against 14.294, query 14.904
  against 14.323.
- **Without it the three kernels tie.** At the recipe's rate exp, static and query end within 0.14% of each other
  (14.904–14.924), against 0.46% with QK normalization (14.257–14.323), and exp no longer leads.
- **Doubling the rate does not recover the loss.** It moves the plain runs by −0.58% (static) to +0.30% (query; exp
  +0.27%). With QK normalization double the rate helps exp (−0.32%) and hurts query (+2.93%), so at double the plain
  query run is only 1.40% behind.
- **`e^s h_t(z)` overflows without QK normalization.** Its Mosaic kernel computes the exp prefactor unshifted in FP32,
  and nothing bounds the scores: both runs stopped on a nonfinite loss during warmup (455 updates), at updates 273 and
  265, with the attention outputs' RMS nonfinite in 13 and 14 of 15 layers. Until then they trained: validation
  perplexity 205.0 and 201.2 at update 200, against the partners' 179.5 and 160.6. This measures the unshifted
  kernel's range, not the function. The row-power shift (`model.attention_polynomial_shift: row_power`) computes the
  same function, finite at any score, on the blocked and fused kernels only, and the fused one is qualified only on
  Kennel's B200 and B300 at `d_K` 4.

## Limits

- One seed per run, so the plain kernels' order, within 0.14% at the recipe's rate, is not established.
- The partners trained on Kennel (exp and query on a B300, static and `e^s h_t(z)` on H100s) with the plain head-RMS
  arithmetic, and exp unshifted; the plain runs, on ORCD H100s, use the max-abs prescale and exp the row-maximum shift.
  Both are the same functions.
- Static m = 8 has no QK-norm run at double the rate.
- `e^s h_t(z)` has no plain-score result: both runs failed numerically.

## Open

- Should `e^s h_t(z)` be rerun with the row-power shift on the fused kernel? That first needs the kernel qualified on
  an ORCD H100 at `d_K` 64.
- Should a QK-norm static m = 8 run at double the rate be added, as the static runs' missing partner?

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/results/pretraining/polynomial/qk_norm/plain_qk
```
