For each sequence:

- Sample a random orthogonal matrix $Q \in O(8)$.
- Sample a decay $r \sim \mathcal{U}(0.96, 0.995)$ (to preserve unit covariance).
- Starting from $x_0 \sim \mathcal{N}(0, I_8)$, evolve according to
  $$x_{t+1} = r Q x_t + w_t, \qquad w_t \sim \mathcal{N}\bigl(0, (1 - r^2) I_8\bigr)$$
  for $T = 512$ steps.
