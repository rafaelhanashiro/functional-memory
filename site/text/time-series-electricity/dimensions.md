Each entry gives the number of layers × residual stream width $d$.

| Parameters | Transformer++ | GDN |
| --- | --- | --- |
| 0.87M | 4 × 128 | 4 × 128 |
| 6.9M | 8 × 256 | 8 × 256 |
| 23M | 12 × 384 | 16 × 320 |

Let $n_h$ denote the number of heads.

| Backbone | Key $d_K$ | Value $d_V$ |
| --- | --- | --- |
| Transformer++ | $d/n_h$ | $d/n_h$ |
| GDN | $3d/(4n_h)$ | $2d_K$ |
