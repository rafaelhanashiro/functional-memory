Each head starts at $S_0=0$. The gate $\alpha_i$ controls retention and $\beta_i$ sets the update size.

$$
\begin{aligned}
D_i &= \alpha_i S_{i-1}\\
S_i &= D_i+\beta_i k_i(v_i-D_i^\top k_i)^\top\\
o_i &= S_i^\top q_i/\sqrt{d_K}
\end{aligned}
$$

We use the [Flash Linear Attention (FLA) implementation](https://github.com/fla-org/flash-linear-attention/blob/516143e31fce09925e6c39ac37148444bad176c4/fla/layers/gated_deltanet.py) with gated RMSNorm on the output.
