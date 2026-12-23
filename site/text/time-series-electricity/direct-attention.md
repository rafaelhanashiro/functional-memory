Let $x_i\in\mathbb R^d$ be the residual stream at patch $i$ after RMSNorm. For $j\le i$, the attention score is $s_{ij}=q_i^\top k_j/\sqrt{d_K}$. Each head returns $\sum_{j\le i}w_{ij}v_j$.

| Model | Input | Weight $w_{ij}$ |
| --- | --- | --- |
| Softmax | $s_{ij}$ | $e^{s_{ij}}/\sum_{\ell\le i} e^{s_{i\ell}}$ |
| Exp | $s_{ij}$ | $e^{s_{ij}-\max_{\ell\le i}s_{i\ell}}$ |
| Fixed linear | $s_{ij}$ | $s_{ij}$ |
| Query ($m = 4$ or $m = 8$) | $s_{ij}$ | $\sum_{r=0}^m a_r(x_i)s_{ij}^r$ |
| SoS $m$ | $z=\operatorname{softplus}(s_{ij})$ | $e^{s_{ij}}[U_i(z)^2+V_i(z)^2]$ |
| TPA (L2) | $\displaystyle u_{ij}=\max\!\left(0,1+\frac{s_{ij}-\max_{k\le i}s_{ik}}{R}\right)$ | $\displaystyle a_1(x_i)\frac{u_{ij}^8}{\sqrt{\sum_{k\le i}u_{ik}^{16}}} + a_2(x_i)\frac{u_{ij}}{\sqrt{\sum_{k\le i}u_{ik}^2}}$ |
| TPA (L1) | $\displaystyle u_{ij}=\max\!\left(0,1+\frac{s_{ij}-\max_{k\le i}s_{ik}}{R}\right)$ | $\displaystyle a_1(x_i)\frac{u_{ij}^8}{\sum_{k\le i}u_{ik}^8} + a_2(x_i)\frac{u_{ij}}{\sum_{k\le i}u_{ik}}$ |

**Query** is a polynomial of degree $m$ whose signed coefficients depend on the current token $x_i$. **SoS** uses two query-dependent polynomials of degrees $m/2$ and $m/2-1$. We test $m=4$ and $8$ for both families in the main comparisons.

The [ablations](#ablations) also test lower degrees and **Static** polynomials, which learn a fixed set of coefficients per head. **Affine** is the degree-one Static model.

Softmax divides by the causal row sum. Exp, fixed linear, Query and SoS use per-head RMSNorm on the weighted sum of values. Both **Truncated Power Attention (TPA)** variants keep RMSNorm on queries and keys and omit it on the head output. Both coefficients $a_1(x_i)$ and $a_2(x_i)$ are signed and query-dependent.
