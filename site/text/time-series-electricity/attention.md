For each Transformer++ head, let $h_i$ be the normalized input and $s_{ij}=q_i^\top k_j/\sqrt{d_K}$ the score for patch $j\le i$.

| Model | Weight $w_{ij}$ |
| --- | --- |
| Softmax | $e^{s_{ij}}/\sum_{\ell\le i}e^{s_{i\ell}}$ |
| exp | $e^{s_{ij}}$ |
| Linear | $s_{ij}$ |
| Static poly (Static $m$) | $\sum_{r=0}^{m}a_r s_{ij}^r$ |
| Query poly (Poly $m$) | $\sum_{r=0}^{m}a_r(h_i)s_{ij}^r$ |
| Sum of squares (SoS $m$) | $e^{s_{ij}}\!\left[U_i(z)^2+V_i(z)^2\right]$ |

Static coefficients are learned constants. **Static 1** learns $a_0+a_1s_{ij}$, while **Linear** fixes $a_0=0$ and $a_1=1$. Query-dependent coefficients take the form $a_r(h)=b_r+c_r\tanh(u_r^\top h)$.

For **SoS**, $z=\operatorname{softplus}(s_{ij})$. The polynomials $U_i,V_i$ have query-dependent coefficients and degrees $m/2$ and $m/2-1$. We test $m\in\{4,8\}$.

Only softmax normalizes the weights to sum to one. The other models apply per-head RMSNorm to $\sum_{j\le i} w_{ij}v_j$.
