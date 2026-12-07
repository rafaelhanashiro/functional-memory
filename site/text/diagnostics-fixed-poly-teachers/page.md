In this teacher-student setup, we show how a learned static poly can beat exp due to its learned shape.

> [!note] Setup
> - **Architecture:** 
>    - 2-layer, 1-head, $d = 32$, $d_K = 4$, $d_V = 32$, SwiGLU width $96$, $V = 64$, context $T = 64$.
>    - $\approx 27.4\text{k}$ parameters.
>    - Per-head RMSNorm:
>   $$y_t = \operatorname{RMSNorm}\!\left(\sum_{j \le t} \phi(s_{tj})\, v_j\right), \qquad s_{tj} = \frac{e^{\gamma}\, q_t^\top k_j}{\sqrt{d_K}}.$$
> - **Teachers:** the same $\phi$ is applied to both layers:
>   - **Fixed linear:** $\phi(s) = s$.
>   - **Fixed concave:** $\phi(s) = 1 + s - s^2$.
>   - **Exp control:** $\phi(s) = e^s$.
> - **Sampling:** autoregressive draws at temperature $\tau = 0.05$.
> - **Students:** static is initialized at Taylor.
> - **Metric:** $\mathrm{KL}(p_{\text{teacher}} \,\|\, p_{\text{student}})$.
