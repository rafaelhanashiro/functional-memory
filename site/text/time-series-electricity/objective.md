**Training loss.** We average squared error over all $H$ forecast hours and all $N$ patches. The scale $r_c$ is customer $c$’s RMS demand over the first 28 days.

$$
\begin{aligned}
\ell_i(c,t)&=\frac{1}{H}\|\hat y_i-y_i\|_2^2\\
\mathcal L(\theta)&=\mathbb E_{c,t}\!\left[
\frac{1}{N}\sum_{i=1}^{N}\frac{\ell_i(c,t)}{r_c^2}
\right]
\end{aligned}
$$

We train for 10,000 updates, each with 64 windows sampled at random with replacement. Every 500 updates, we measure standardized mean squared error (sMSE) on the validation set and keep the checkpoint with the lowest score.

**Standardized mean squared error (sMSE).** For each of the 40 unseen test customers $c\in\mathcal C$, we score the final patch's forecast $\hat y_N$ on the same 90 test windows $t\in\mathcal T$. We divide each customer's MSE by their historical demand variance $\sigma_c^2$, then average across customers.

$$
\begin{aligned}
\mathrm{MSE}_c &= \frac{1}{90}\sum_{t\in\mathcal T}\ell_N(c,t) \\
\sigma_c^2 &= \operatorname{Var}_{1\le j\le 15{,}360}(X_{c,j}) \\
\mathrm{sMSE}_{\mathrm{test}} &= \frac{1}{40}\sum_{c\in\mathcal C}
\underbrace{\frac{\mathrm{MSE}_c}{\sigma_c^2}}_{\mathrm{sMSE}_c}
\end{aligned}
$$
