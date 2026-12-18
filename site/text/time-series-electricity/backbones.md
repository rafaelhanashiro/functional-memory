**Transformer++** uses causal attention, RMSNorm and SwiGLU. **Gated DeltaNet (GDN)** uses short convolutions and a recurrent state.

A shape of $4\times128$ means four layers with residual stream width $d=128$.

| Size | Transformer++ | GDN |
| --- | --- | --- |
| 0.87M | 4 × 128 | 4 × 128 |
| 6.9M | 8 × 256 | 8 × 256 |
| 23M | 12 × 384 | 16 × 320 |

**Per-head dimensions.** Let $n_h$ denote the number of heads.

| Backbone | Key $d_K$ | Value $d_V$ |
| --- | --- | --- |
| Transformer++ | $d/n_h$ | $d/n_h$ |
| GDN | $3d/(4n_h)$ | $2d_K$ |

[Scaling](#scaling) fixes $d_K=d_V=64$ by using 2, 4 and 6 heads as $d$ increases. [Horizon](#horizon) and [Model comparison](#comparison) test $n_h\in\{1,2,4\}$ at each size.
