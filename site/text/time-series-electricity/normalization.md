We stabilize the variance to handle nearly constant histories.

$$
\begin{aligned}
\mu_i &= \frac{1}{iP}\sum_{j=1}^{iP} x_j \\
q_i &= \frac{1}{iP}\sum_{j=1}^{iP} x_j^2 \\
v_i &= \max(0,q_i-\mu_i^2)\\
s_i^2 &= v_i+0.01q_i+10^{-6}
\end{aligned}
$$
