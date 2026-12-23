Let $h_i$ be the normalized token entering a Transformer++ block and $s_{ij}=q_i^\top k_j/\sqrt{d_K}$ for $j\le i$. Each head returns $\sum_{j\le i}w_{ij}v_j$.

**Truncated Power Attention (TPA)** measures each score relative to the best match. A head learns a radius $R>0$. The best match gets $u_{ij}=1$, and scores at least $R$ below it get zero.

$$
u_{ij}=\max\!\left(0,1+\frac{s_{ij}-\max_{k\le i}s_{ik}}{R}\right)
$$

Both variants mix a sharp eighth power with a broader linear term. They differ in how they scale each power before mixing.

| Model | Weight $w_{ij}$ |
| --- | --- |
| Softmax | $e^{s_{ij}}/\sum_{\ell\le i} e^{s_{i\ell}}$ |
| Exp | $e^{s_{ij}-\max_{\ell\le i}s_{i\ell}}$ |
| Fixed linear | $s_{ij}$ |
| Query ($m = 4$ or $m = 8$) | $\sum_{r=0}^m a_r(h_i)s_{ij}^r$ |
| SoS $m$ | $e^{s_{ij}}[U_i(z)^2+V_i(z)^2]$ |
| TPA (L2) | $\displaystyle a_{i,8}\frac{u_{ij}^8}{\sqrt{\sum_{k\le i}u_{ik}^{16}}} + a_{i,1}\frac{u_{ij}}{\sqrt{\sum_{k\le i}u_{ik}^2}}$ |
| TPA (L1) | $\displaystyle a_{i,8}\frac{u_{ij}^8}{\sum_{k\le i}u_{ik}^8} + a_{i,1}\frac{u_{ij}}{\sum_{k\le i}u_{ik}}$ |

**Query** is a polynomial of degree $m$ whose signed coefficients depend on the current token $h_i$. **SoS** uses $z=\operatorname{softplus}(s_{ij})$ and two query-dependent polynomials of degrees $m/2$ and $m/2-1$. We test $m=4$ and $8$ for both families in the main comparisons.

The [ablations](#ablations) also test lower degrees and **Static** polynomials, which learn a fixed set of coefficients per head. **Affine** is the degree-one Static model.

Softmax divides by the causal row sum. Exp, fixed linear, Query and SoS use per-head RMSNorm on the weighted sum of values. Both TPA variants keep RMSNorm on queries and keys and omit it on the head output. Their signed coefficients $a_{i,p}$ depend on $h_i$.
