In-context regression $(x_1, y_1), \dots, (x_n, y_n)$ with $x_i \sim \mathcal{N}(0, I_8)$ and $y_i \in \mathbb{R}^4$ (zero mean, unit variance; noise floor $0.0025$).

> [!note] Setup
> - **Architecture:**
>   - 4-layer Transformer++, $d \in \{64, 128, 256\} \times H \in \{1, 2, 4\}$ ($d_K = d_V = d / H$, fixed SwiGLU $= 384$), QKnorm.
>   - Linear input/output layers (`13 → d` and `d → 4`) in place of token embedding and `lm_head`.
> - **Token packing:** alternating query `[x_i, 0, 0]` and example `[x_i, y_i, 1]` tokens ($n = 32$ pairs, $T = 64$); MSE on queries only.
> - **Init:** polynomials start from Taylor.
> - **Training:** 60,000 updates $\times$ 64 fresh sequences, cosine lr $10^{-3} \to 10^{-5}$, 2 seeds (11, 23). Late MSE scores the second half of pairs (ID $16\text{–}31$; OOD length $32\text{–}63$ at $T = 128$; OOD $2\times$ scale normalized).
