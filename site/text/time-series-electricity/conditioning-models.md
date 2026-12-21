**Base** predicts all 96 hours from one final hidden state. The other variants run the same final block once per forecast day $b\in\{1,2,3,4\}$ and keep its 24 outputs.

For normalized patch state $h_i$ and learned day embedding $e_b$, let $u_{ib}=h_i+e_b$. Keys and values use $h_i$ for every day.

| Variant | Query input | Effect on attention |
| --- | --- | --- |
| Base | $h_i$ | No day input |
| Query | $u_{ib}$ | Only the query changes |
| exp temp. | $u_{ib}$ | Multiply the score by $\gamma(u_{ib})$ |
| Poly / SoS coeff. | $u_{ib}$ | Compute coefficients from $u_{ib}$ |

Here $\gamma(u)=\exp(a\tanh(w^\top u))$. We test exp, Poly 4, Poly 8, SoS 4 and SoS 8, each with three variants.
