A minimal Transformer++ teacher–student setup where static polynomial attention beats exponential attention because of its kernel shape, while learning from scratch with standard Taylor initialization.

> [!note] Setup
> - **Architecture:** 2-layer, 1-head Transformer++ ($d = 32$, $d_K = 4$, $d_V = 32$, SwiGLU width $96$, $V = 64$, context $T = 64$, $\approx 27.4\text{k}$ parameters), with unnormalized causal attention and per-head RMSNorm:
>   $$y_t = \operatorname{RMSNorm}\!\left(\sum_{j \le t} \phi(s_{tj})\, v_j\right), \qquad s_{tj} = \frac{e^{\gamma}\, q_t^\top k_j}{\sqrt{d_K}}.$$
> - **Teachers (3 seeds: 11, 23, 37):** within each seed, three frozen teachers share the exact same backbone and differ only in $\phi$, applied to both layers:
>   - **Fixed linear:** $\phi(s) = s$ ($100\%$ $H_1$ Hermite energy, $49.2\%$ negative weights).
>   - **Fixed concave:** $\phi(s) = 1 + s - s^2$ ($33\%$ $H_1$, $67\%$ $H_2$ for $s \sim \mathcal{N}(0,1)$; peaks at $s = 0.5$ and turns negative in both tails; $34.9\%$ negative weights).
>   - **Exponential control:** $\phi(s) = e^s$.
> - **Sampling:** autoregressive draws at readout temperature $\tau = 0.05$, $p_{\text{teacher}}(y \mid x_{\le t}) = \operatorname{softmax}(z_{\text{teacher}} / \tau)$, keeping teacher logit std $\approx 2.26$ ($\mathrm{KL}(p_{\text{teacher}} \,\|\, u) \approx 1.8$–$2.0\text{ nats}$).
> - **Students:** independently initialized exponential and static degree-4 polynomial students ($\phi(s) = \sum_{r=0}^4 c_r s^r$, learned per layer from Taylor $c_r = 1/r!$) trained on the same $16.78\text{M}$ sampled tokens ($8{,}192$ AdamW updates, batch $32$, $\text{lr} = 3\times 10^{-3} \to 3\times 10^{-4}$, $\text{wd} = 0.01$).
> - **Metric:** held-out conditional $\mathrm{KL}(p_{\text{teacher}}(\cdot \mid x_{\le t}) \,\|\, p_{\text{student}}(\cdot \mid x_{\le t}))$ over $512$ test sequences ($32{,}768$ positions).

**Why this setup separates $\phi$:** $H = 1$ prevents two exponential heads from subtracting to imitate signed or non-monotonic weights, while $d_K = 4 \ll V$ and $T > d_V$ keep attention an information bottleneck the MLP cannot bypass. Keeping a non-zero linear ($H_1$) term avoids the high-degree Hermite saddle where random scores $(s, s^*)$ with correlation $\rho \approx 0$ have overlap $\mathbb{E}[H_r(s)H_r(s^*)] = r!\,\rho^r \approx 0$, allowing gradient descent to align $Q, K$ first and then bend the polynomial away from Taylor.
