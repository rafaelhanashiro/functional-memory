Let $x_i\in\mathbb R^d$ be the residual stream at patch $i$ after RMSNorm. Every model in the table applies RMSNorm to queries and keys. Each layer learns a score scale $e^{\gamma_h}$ per head $h$.

For $j\le i$, the score is $s_{ij}=e^{\gamma_h}q_i^\top k_j/\sqrt{d_K}$. Each head computes $\sum_{j\le i}w_{ij}v_j$.

| Model | Input | Weight $w_{ij}$ |
| --- | --- | --- |
| Softmax | $s_{ij}$ | $e^{s_{ij}}/\sum_{\ell\le i} e^{s_{i\ell}}$ |
| Exp<sup>∗</sup> | $s_{ij}$ | $e^{s_{ij}-\max_{\ell\le i}s_{i\ell}}$ |
| Fixed linear<sup>∗</sup> | $s_{ij}$ | $s_{ij}$ |
| Query<sup>∗</sup> ($m = 4$ or $m = 8$) | $s_{ij}$ | $\sum_{r=0}^m a_r(x_i)s_{ij}^r$ |
| SoS<sup>∗</sup> ($m = 4$ or $m = 8$) | $z=\operatorname{softplus}(s_{ij})$ | $e^{s_{ij}}[U_i(z)^2+V_i(z)^2]$ |
| TPA (L2) | $\displaystyle u_{ij}=\max\!\left(0,1+\frac{s_{ij}-\max_{k\le i}s_{ik}}{R}\right)$ | $\displaystyle a_1(x_i)\frac{u_{ij}^8}{\sqrt{\sum_{k\le i}u_{ik}^{16}}} + a_2(x_i)\frac{u_{ij}}{\sqrt{\sum_{k\le i}u_{ik}^2}}$ |
| TPA (L1) | $\displaystyle u_{ij}=\max\!\left(0,1+\frac{s_{ij}-\max_{k\le i}s_{ik}}{R}\right)$ | $\displaystyle a_1(x_i)\frac{u_{ij}^8}{\sum_{k\le i}u_{ik}^8} + a_2(x_i)\frac{u_{ij}}{\sum_{k\le i}u_{ik}}$ |

<sup>∗</sup> These models apply RMSNorm to each head’s output before concatenation.
