Let $x_i$ be the residual stream after pre-attention RMSNorm. Each head uses QK normalization and RoPE with a learned score scale. Write $s_{ij}=q_i^\top k_j/\sqrt{64}$ and $\Delta_{ij}=s_{ij}-\max_{t\le i}s_{it}$ over valid causal keys.

**Basis Expansion Attention (BEA)** combines two functions of the same scores. We normalize each band separately over keys, then mix them with signed coefficients that depend on the query.

$$
w_{ij} = \sum_{p\in\{8,1\}} a_p(x_i)\frac{u_{ij}^p}{Z_{i,p}},
\qquad a(x_i)=b+\frac{W^\top x_i}{\sqrt{640}}.
$$

Let $L_r=\lVert(u_{ij}^p)_{j\le i}\rVert_r$ for a given query and power. Truncated Power Attention (TPA) and the mixture of softmaxes (MoS) use the following settings.

| Attention | Input $u_{ij}$ | Denominator $Z_{i,p}$ |
| --- | --- | --- |
| TPA (L1) | $\max(0,1+\Delta_{ij})$ | $L_1$ |
| TPA (L2) | $\max(0,1+\Delta_{ij})$ | $L_2$ |
| TPA (geometric L1–L2) | $\max(0,1+\Delta_{ij})$ | $L_1^{1-\alpha}L_2^\alpha$ |
| MoS | $\exp(\Delta_{ij})$ | $L_1$ |

The geometric variant learns $\alpha=\sigma(4\theta)$ separately for each layer, head and band, starting at $0.5$. All four BEA models start with $b=(1,0)$, $W=0$ and a per-head score multiplier of $1/6$. TPA fixes the cutoff radius at one. MoS combines $\operatorname{softmax}(8s)$ and $\operatorname{softmax}(s)$ with the same signed readout.

**Baselines.** Softmax divides $\exp(\Delta_{ij})$ by its sum over keys. Exp + HeadRMSNorm uses the unnormalized exponential and applies RMSNorm to the weighted sum of values in each head. Both baselines start with a score multiplier of one.
