> [!note] SoS model
>
> Let $s$ be the attention score. The SoS model is given by
> $$h(s;x) = q_1^2(s;x)+q_2^2(s;x)$$
> where $\text{deg}(q_1)=m/2$ and $\text{deg}(q_2)=m/2-1$.

Let $\text{sp}(s)=\text{softplus}(s)$. We consider four types of models for different weight functions $w$:

| Variant | Attention weight | Note |
|---|---|---|
| Raw score | $w(s)$ | |
| Softplus input | $w(\text{sp}(s))$ | |
| Prefactor and raw score | $f(s) w(s)$ | Softplus increases degree by 1 |
| Prefactor and softplus input | $f(s) w(\text{sp}(s))$ | Same as above |

Prefactors $f(s)$: $\text{sp}(s)$, $e^s$, $\text{sigmoid}(s)$ and $\text{swish}(s) = s\,\text{sigmoid}(s)$.

>[!red] Intuition:
> - Softplus: negative scores are first transformed into a small number *and then* fed into $w$. E.g., without it, $s^2$ would treat $-100$ and $100$ equally.
> - Prefactor: we additionally get the property that $\text{weight}\to0$ as $s\to-\infty$.
