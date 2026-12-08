Next-state prediction $x_{t+1} \in \mathbb{R}^8$ for an unknown dynamical system inferred in context.

> [!note] Setup
> - **Architecture:**
>   - 4-layer Transformer++, $d \in \{64, 128, 256\} \times H \in \{1, 2, 4\}$ ($d_K = d_V = d / H$, fixed SwiGLU $= 384$), QKnorm.
>   - Linear input/output layers (`8 → d` and `d → 8`) in place of token embedding and `lm_head`.
> - **Init:** polynomials start from Taylor.
> - **Training:** 60,000 updates $\times$ 64 fresh sequences ($T = 64$), cosine lr $10^{-3} \to 10^{-5}$, MSE loss, 2 seeds (11, 23).
> - **Metric:** held-out late MSE (ID steps $32\text{–}63$; OOD length $64\text{–}127$ at $T = 128$; OOD $2\times$ scale normalized so zero predictor $= 1.0$). Bayes floor $\approx 0.0444$.
