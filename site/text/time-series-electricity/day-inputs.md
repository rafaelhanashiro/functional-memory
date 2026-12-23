**Base** predicts all 96 hours from one final hidden state. For day $b\in\{1,2,3,4\}$, the conditioned models add a learned offset $e_b$ to the normalized residual stream $x_i$ before the final query projection. We keep the 24 outputs for that day. Keys and values stay shared.

| Variant | Inputs using $x_i+e_b$ |
| --- | --- |
| Day in query | The query projection alone |
| Day in query + temperature | The query and a learned per-head score multiplier for Exp or Softmax |
| Day in query + coefficients | The query and coefficient projections for Query, SoS or either TPA variant |

Fixed linear has the query variant only. GDN has no matched day intervention. Each comparison holds the seed, model size, number of heads and learning rate fixed.
