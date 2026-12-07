# Static SoS factors under the softplus prefactor at Q/K width 4

Opened 2026-11-22. Does `z h(z)`, `z = softplus(s)`, with a degree-eight SoS core benefit from query-conditioned
factors when the key width is four? At `d_K` 64 static factors trail query ones by 0.37% under this prefactor
([static_sos](../../../../parametrizations/prefactors/static_sos/README.md)). Static run `r6a0b400f4c68` uses the
narrow query control `rabfbab32a594`: both use the same initial kernel and backbone, RoPE, the max-abs head RMSNorm
implementation and 7,570 updates. The static variant removes the query projection and amplitude and learns one set
of factors per head and layer, so it has fewer parameters
([methods and launch](../../../../../../README.md#static-prefactor-comparison-at-key-width-four)). Home cluster: Kennel.

| Factors | Run | Best (terminal) | vs query | vs exp |
| --- | --- | ---: | ---: | ---: |
| Query, `b_j + a_j tanh(W_j^T x_t)` | `rabfbab32a594` | 19.463 (19.471) | – | +1.42% |
| Static | `r6a0b400f4c68` | 19.680 (19.691) | +1.11% | +2.55% |

exp `r2739c80cc032` reaches 19.190 (19.201).

- **Query factors help more at `d_K` 4:** static factors trail by 1.11%, against 0.37% at `d_K` 64.
- Limits: one seed, so the gap is at the edge of one seed's noise (about 0.6–0.7% at `d_K` 64); both runs trained on
  a B200.

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/results/pretraining/polynomial/dk_scaling/dk4/narrow_static_sos
```
