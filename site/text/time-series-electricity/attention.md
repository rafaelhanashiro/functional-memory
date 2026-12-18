For each Transformer++ head, let $h_i$ be the normalized input and $s_{ij}=q_i^\top k_j/\sqrt{d_K}$ the score for patch $j\le i$.

| Model | Weight $w_{ij}$ |
| --- | --- |
| Softmax | $e^{s_{ij}}/\sum_{\ell\le i}e^{s_{i\ell}}$ |
| exp | $e^{s_{ij}}$ |
| Linear | $s_{ij}$ |
| Static poly (Static $m$) | $\sum_{r=0}^{m}a_r s_{ij}^r$ |
| Query poly (Poly $m$) | $\sum_{r=0}^{m}a_r(h_i)s_{ij}^r$ |

Static coefficients are learned constants. **Static 1** learns $a_0+a_1s_{ij}$, while **Linear** fixes $a_0=0$ and $a_1=1$. Query-dependent coefficients take the form $a_r(h)=b_r+c_r\tanh(u_r^\top h)$.

Only softmax normalizes the weights to sum to one. The other models apply per-head RMSNorm to $\sum_{j\le i} w_{ij}v_j$.
