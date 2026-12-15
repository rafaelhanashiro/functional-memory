# Starting head scale at Q/K width 64

Opened 2026-12-07. Does a lower starting temperature help? QK RMSNorm multiplies each head's queries by a learned
scale `exp(gamma_h)` before RoPE, which scales every score in the head, and `gamma_h` starts at 0, a scale of 1. These
runs start the scale at `c` instead (`model.qk_norm_head_scale_initial: c`, `gamma_h(0) = log c`); it still trains.
Each run copies a partner at scale 1: their recipes match in every model and optimizer setting except the starting
scale, with settings left unset read at their defaults. All train the 15-layer width-896 shape for 7,570 updates at
Q/K width 64 and twice the recipe's learning rate, seed 42; exp on the fused kernel and the polynomials (degree-eight
sum-of-squares cores, `z = softplus(s)`) on Mosaic. Home cluster: Kennel.

## Runs

Validation perplexity, best with terminal in parentheses; every best is at update 7,500.

| Kernel | Starting scale | Best (terminal) | At scale 1 | Change |
| --- | ---: | ---: | ---: | ---: |
| exp | 2 | 14.068 (14.077) `r3359e56ed601` | 14.212 (14.215) `r19dfa87cb7ed` | −1.01% |
| exp | 3 | 14.151 (14.155) `r311e26680a92` | 14.212 (14.215) `r19dfa87cb7ed` | −0.43% |
| exp | 4 | 14.234 (14.241) `r31326de52dca` | 14.212 (14.215) `r19dfa87cb7ed` | +0.15% |
| Static `e^s h(z)` | 1.5 | 14.112 (14.117) `rd9519424237f` | 14.053 (14.057) `r5373bdd75d07` | +0.42% |
| Tanh query `e^s h_t(z)`, W decay | 1.5 | 14.126 (14.129) `r9e7aaab7ea25` | 14.001 (14.009) `r39d0469cc122` | +0.89% |
| Tanh query `e^s h_t(z)`, W decay | 2 | 14.175 (14.178) `r8a8bcbf9b0bf` | 14.001 (14.009) `r39d0469cc122` | +1.24% |
| Tanh query `e^s h_t(s)`, W decay | 1.5 | 14.167 (14.171) `r665f01cb4b89` | 14.063 (14.066) `r76b9aa49fe23` | +0.74% |
| Tanh query `softplus(s) h_t(s)`, W decay | 2 | 14.171 (14.178) `rad6cb202a983` | 14.166 (14.170) `rf93d2b71f731` | +0.04% |
| Tanh query `z h_t(z)`, W decay | 2 | 14.160 (14.165) `r9862822c2e13` | 14.168 (14.173) `r752878a0a030` | −0.06% |
| Static `h(z)` | 2 | 14.126 (14.132) `r95e8d1e6374f` | not trained | |
| Tanh query `h_t(z)`, W decay | 2 | 14.087 (14.093) `r6de407844e3a` | not trained | |

## Findings

- **Exp gains from a higher start, most at 2.** Starting at 2 lowered best perplexity by 1.01% (14.068 against
  14.212), at 3 by 0.43%, and starting at 4 cost 0.15%.
- **No polynomial gains.** With the exp prefactor every higher start cost 0.42–1.24%, and for query `e^s h_t(z)` more
  at 2 than at 1.5. With the softplus prefactor, `softplus(s) h_t(s)` and `z h_t(z)`, starting at 2 tied (+0.04% and
  −0.06%).
- Static `h(z)` and query `h_t(z)` started at 2 have no partner at scale 1; they are the controls of the query-dependent
  temperature runs in [query_temperature](../query_temperature/README.md).

## Limits

- One seed per run, so changes below a few tenths of a percent are not separated from seed variation.
- Three partners trained on ORCD H100s (exp, query `e^s h_t(z)` and `z h_t(z)`), the sweep on Kennel B200s and, for
  exp at 3 and 4, B300s. The same query `e^s h_t(z)` recipe trained on a Kennel B200 with gradient instrumentation
  (`r11215998f5f6`) reached 14.046, 0.32% above its ORCD partner: as large as several changes here.

## Open

- Does `h(z)` without the prefactor gain from starting at 2? Its partners at scale 1 have not trained.
- Suggested home: a Temperature subpage of Pretraining / Reference Polynomial, with
  [query_temperature](../query_temperature/README.md).

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/staging/head_scale
```
