Next-state prediction $x_{t+1} \in \mathbb{R}^8$ for an unknown dynamical system inferred in context.

> [!note] Setup
> - **Architecture:**
>   - 4-layer Transformer++, $d \in \{64, 128, 256\} \times H \in \{1, 2, 4\}$ ($d_K = d_V = d / H$, fixed SwiGLU $= 384$), QKnorm.
>   - Linear input/output layers (`8 → d` and `d → 8`) in place of token embedding and `lm_head`.
> - **Init:** polynomials start from Taylor.
> - **Training:** cosine lr $10^{-3} \to 10^{-5}$, MSE loss over all $T$ steps, 2 seeds (11, 23). **LDS:** $T = 512$ (30,000 updates $\times$ 32 sequences); **Switching LDS:** $T = 64$ (60,000 updates $\times$ 64 sequences).
> - **Metric:** held-out late MSE over the last $T/2$ steps (noise floor $\approx 0.0444$).
