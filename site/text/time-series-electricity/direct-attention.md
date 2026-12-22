Let $h_i$ be the normalized token entering a Transformer++ block and $s_{ij}=q_i^\top k_j/\sqrt{d_K}$ for $j\le i$. The output combines past values using weights $w_{ij}$.

| Model | Weight |
| --- | --- |
| Softmax | $e^{s_{ij}}/\sum_{\ell\le i} e^{s_{i\ell}}$ |
| Exp | $e^{s_{ij}-\max_{\ell\le i}s_{i\ell}}$ |
| Fixed linear | $s_{ij}$ |
| Query ($m = 4$ or $m = 8$) | $\sum_{r=0}^m a_r(h_i)s_{ij}^r$ |
| SoS $m$ | $e^{s_{ij}}[U_i(z)^2+V_i(z)^2]$ |
| TPA (8, 1) | A learned mixture of an eighth power and a linear term |

**Query** is a polynomial of degree $m$ whose signed coefficients depend on the current token $h_i$. **SoS** uses $z=\operatorname{softplus}(s_{ij})$ and two query-dependent polynomials of degrees $m/2$ and $m/2-1$. We test $m=4$ and $8$ for both families in the main comparisons.

The [ablations](#ablations) also test lower degrees and **Static** polynomials, which learn a fixed set of coefficients per head. **Affine** is the degree-one Static model.

Softmax divides by the causal row sum. Exp, fixed linear, Query and SoS use per-head RMSNorm on the weighted sum of values. **Truncated Power Attention (TPA)** scales each power separately before mixing them. We use TPA (8, 1) throughout.
