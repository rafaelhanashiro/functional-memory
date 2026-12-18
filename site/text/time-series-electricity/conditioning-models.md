In [Horizon](#horizon), the final block can add a learned embedding $e_b$ for forecast day $b=1,\ldots,4$. Write $u_{ib}=h_i+e_b$. Keys and values always use $h_i$.

| Variant | Query input | Additional day input |
| --- | --- | --- |
| exp base, Poly base | $h_i$ | None |
| exp query, Poly query | $u_{ib}$ | None |
| exp temp. | $u_{ib}$ | Score multiplier $\gamma(u_{ib})$ |
| Poly coeff. | $u_{ib}$ | Coefficients $a_r(u_{ib})$ |

Here $\gamma(u)=\exp(a\tanh(w^\top u))$. All three Poly variants use degree four.
