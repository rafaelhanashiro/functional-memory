# Plain scaled dot-product attention at Q/K width 64: the follow-ups

Opened 2026-12-07. The placed [plain-score comparison](../../results/pretraining/polynomial/qk_norm/plain_qk/README.md)
left two questions open. Does `e^s h_t(z)` train on plain scores when its exp prefactor cannot overflow? And how does
static m = 8 with QK normalization fare at double the rate, the plain static run's missing partner? Three runs answer
them, each a recipe of that comparison with one change:

- `rd312f6714da3` and `ra3d7d55fd30d` are the failed plain `e^s h_t(z)` runs (`rb5bb8108531a` and `re3780dce6dd6`,
  degree-eight core, at the recipe's rate and at double) on the row-power shifted fused kernel
  (`model.attention_backend: fused`, `model.attention_polynomial_shift: row_power`). It computes the same function in
  units of each row's largest key bound, so it stays finite at any score. It was qualified at Q/K width 64 on an ORCD
  H100 first (job 32025924).
- `rc6c874325e51` is static m = 8 with QK normalization at double the rate: `r9c69dd7cfc8d` at twice its peak and floor
  rates, with the max-abs prescale and ORCD's copies of the dataset manifests, which is `r5c251173cc80` with both QK
  switches on.

Everything else, seed 42 and the 7,570-update schedule of the 15-layer width-896 shape, is the source run's. Methods
and launch: [plain scaled dot-product attention](../../README.md#plain-scaled-dot-product-attention-at-key-width-64).
Home cluster: ORCD.

## Runs

Validation perplexity, best with terminal in parentheses; every best is at update 7,500.

| Kernel | Rate | QK norm | Plain scores | Change |
| --- | --- | ---: | ---: | ---: |
| `e^s h_t(z)`, core 8 | 1x | 14.067 (14.069) `raeaa47865867` | 14.372 (14.377) `rd312f6714da3` | +2.17% |
| `e^s h_t(z)`, core 8 | 2x | 14.001 (14.009) `r39d0469cc122` | numerical failure at update 1,761 `ra3d7d55fd30d` | |
| Static, m = 8 | 2x | 14.573 (14.577) `rc6c874325e51` | 14.827 (14.835) `r5c251173cc80` | +1.75% |

The QK-norm `e^s h_t(z)` runs trained on Mosaic; the plain ones here train on the row-power fused kernel.

## Findings

- **On the overflow-safe kernel, `e^s h_t(z)` trains on plain scores at the recipe's rate and is the best plain
  kernel.** It reaches 14.372, 3.6–3.7% ahead of exp, static and query on plain scores (14.904–14.924); with QK
  normalization it leads the same three by 1.3–1.8%. QK normalization still helps it, by 2.17%, against 4.1–4.7% for
  the other three.
- **At double the rate it fails.** From update 1,410, five updates' gradient norms passed five times the running
  median of about 0.2: 2,645, 97, 82,990, 7.2 and 22,436 before clipping to 1.0. At update 1,761 the gradient's
  norm overflowed FP32 at a finite forward loss (2.92), a recorded numerical failure; the gradient itself was finite
  (clipping by that infinite norm left every parameter finite). Until then it trailed its QK-norm partner: 22.23
  against 20.97 at update 1,500 (+5.99%).
- **The run at the recipe's rate spiked too, and held.** Seven updates passed the same threshold from update 3,890, the
  largest at 3,890 (852.7) and 6,263 (775.9). Clipping contained each.
- **Static m = 8 with QK normalization loses at double the rate.** It reaches 14.573, 1.95% behind 14.294 at the
  recipe's rate, as query does (+2.93%) and unlike exp (−0.32%). The plain static run at double trails it by 1.75%, so
  static's gap at each side's better rate stays 3.73% (14.827 against 14.294).

## Limits

- One seed per run.
- The row-power runs compute their partners' function with other arithmetic: the shifted fused kernel, not Mosaic's
  unshifted one. `raeaa47865867` and `r9c69dd7cfc8d` trained on Kennel H100s with the plain head-RMS arithmetic; the
  runs here and `r39d0469cc122`, on ORCD H100s, use the max-abs prescale. Both are the same functions.
- The cause of the failure at double the rate is not established (Open).

## Open

- Is the failure at double the rate a defect of the fused row-power kernel's backward pass, or the function's own
  gradient at these scores? Its pre-update states at 1,410, 1,586, 1,720 and 1,761 are retained. An unrecorded replay
  of update 1,761 from its pre-update state (job 32125167) matched the run's batch, RNG and state. One of its 16
  microbatches had a gradient norm of 5.4e21 (attention coefficients 4.7e21, token embedding 2.7e21, QKV projection
  2.7e20) at a normal loss of 3.08, against 0.28–0.58 for the others. The blocked reference could not run: a
  microbatch needed 1.24 TiB, and a single sequence still 82 GiB, against 54 GiB free on the GPU. A per-sequence,
  per-layer, per-head comparison would fit, at about one H100-hour. The run at the recipe's rate hints at the
  arithmetic: an execution that preemption discarded spiked at update 7,210 (16.7), while the one that repeated those
  updates from the same checkpoint at 7,000 had a gradient norm of 0.18 there, at a training loss within 6e-5 (2.71821
  against 2.71826; training is not bitwise reproducible, so their parameters differed slightly).
- Suggested home: the placed [plain-score comparison](../../results/pretraining/polynomial/qk_norm/plain_qk/README.md),
  whose two open questions these runs answer.

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/staging/plain_qk_followups
```
