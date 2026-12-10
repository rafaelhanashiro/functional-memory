Next-state prediction $x_{t+1} \in \mathbb{R}^{d_{\text{state}}}$ for an unknown dynamical system inferred in context ($d_{\text{state}} = 8$ for LDS, $d_{\text{state}} = 4$ for mixed-degree Chebyshev DS).

> [!note] Setup
> - **Architecture:**
>   - 4-layer Transformer++, $d \in \{64, 128, 256\} \times H \in \{1, 2, 4\}$ ($d_K = d_V = d / H$, fixed SwiGLU $= 384$), QKnorm.
>   - Linear input/output layers (`d_state → d` and `d → d_state`) in place of token embedding and `lm_head`.
> - **Init:** polynomials start from Taylor.
> - **Training:** 30,000 updates $\times$ 32 fresh sequences ($T = 512$), cosine lr $10^{-3} \to 10^{-5}$, MSE loss over all $T$ steps, 5 seeds (11, 23, 37, 53, 71).
> - **Metric:** held-out late MSE over the last $T/2$ steps (noise floor $\approx 0.0444$).
