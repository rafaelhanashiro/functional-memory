For each sequence:

- Sample a $4 \times 4$ matrix $W$ with unit-norm rows drawn uniformly on the unit sphere $S^3$.
- Sample a degree $k \in \{1, 2, 3\}$ uniformly at random (held fixed for the sequence), selecting one of the mutually orthogonal, unit-variance Chebyshev polynomials of the second kind on $S^3$ (applied elementwise):
  $$U_1(z) = 2z, \qquad U_2(z) = 4z^2 - 1, \qquad U_3(z) = 8z^3 - 4z.$$
- Sample a decay $r \sim \mathcal{U}(0.96, 0.995)$ (to preserve unit variance).
- Starting from $x_0 \sim \mathcal{N}(0, I_4)$, normalize $\hat{x}_t = x_t / \|x_t\|_2$ (to keep trajectories bounded) and evolve according to
  $$x_{t+1} = r\, U_k(W \hat{x}_t) + w_t, \qquad w_t \sim \mathcal{N}\bigl(0, (1 - r^2) I_4\bigr)$$
  for $T = 512$ steps.

Unlike the linear case, the ideal global attention kernel depends on $k$.
