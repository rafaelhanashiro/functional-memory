In Truncated Power Attention (TPA), each head learns a positive radius $R$, initialized to 6. Subtracting the largest visible score anchors the highest weight at one before scaling.

$$
u_{ij}=\max\!\left(0,1+\frac{s_{ij}-\max_{k\le i}s_{ik}}{R}\right)
$$

$$
v_{ij}^{(p)}=\frac{u_{ij}^{p}}{\sqrt{\sum_{k\le i}u_{ik}^{2p}+10^{-6}}}
\qquad
w_{ij}=a_i v_{ij}^{(8)}+b_i v_{ij}^{(1)}
$$

The two signed coefficients are affine functions of $h_i$ and start at $(1,0)$. TPA keeps RMSNorm on queries and keys and omits RMSNorm on the head output. We use the fused Triton implementation.
