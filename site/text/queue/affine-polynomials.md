### Query and SoS without tanh

Can a linear projection plus a bias improve validation perplexity? We replace $b_j+a_j\tanh(x^\top W_j)$ with $g_j(x)=b_j+x^\top W_j/\sqrt{896}$. Each head starts with $b_j=1$ and $W_j=0$, preserving its control’s initial polynomial. This also removes the learned amplitude $a_j$.

| Model | Peak LR | Tanh control | Control best PPL | Affine run | Slurm |
|---|---|---|---:|---|---|
| Query, degree 12 | 1× (0.001) | `r0fceea0627c8` | 14.2256 | `r3d7dcb353642` | 59646 |
| SoS, degree 8 | 2× (0.002) | `r39d0469cc122` | 14.0014 | `r30fa6abb03b0` | 59647 |

Both controls reached their best validation PPL at step 7,500. Query uses $c_r=g_r/r!$. SoS keeps $\exp(s)\,h_t(\operatorname{softplus}(s))$ with factors $F_j=f_j(1+g_j)/2$. Both runs use fused Mosaic attention, seed 42 and 7,570 updates.
