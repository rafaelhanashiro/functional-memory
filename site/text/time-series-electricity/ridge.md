For each history length $n=iP$, we fit a separate ridge model to predict the next $H$ readings.

$$
\begin{aligned}
R_i &= \mu_i\mathbf{1}_H + W_i(x_{1:n}-\mu_i\mathbf{1}_n)\\
W_i &\in \mathbb R^{H\times n}
\end{aligned}
$$

We fit $W_i$ on 640,000 windows using the same [customer weights](#training) and an $\ell_2$ penalty. Validation selected $\lambda=10^{-4}$.

With all $L=336$ hours of history, ridge alone achieved **test sMSE 0.11822**.
