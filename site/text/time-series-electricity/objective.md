**Training loss.** We average squared error over all $H$ forecast hours and all $N$ patches. The scale $r_c$ is customer $c$’s RMS demand over the first 28 days.

$$
\begin{aligned}
\ell_i(c,t)&=\frac{1}{H}\|\hat y_i-y_i\|_2^2\\
\mathcal L(\theta)&=\mathbb E_{c,t}\!\left[
\frac{1}{N}\sum_{i=1}^{N}\frac{\ell_i(c,t)}{r_c^2}
\right]
\end{aligned}
$$

We train for 10,000 updates of 64 windows each, validate every 500 updates and keep the checkpoint with the lowest validation sMSE.

**Evaluation.** We score only $\hat y_N$ on 90 disjoint forecasts for each of 40 unseen customers. We divide each customer's error by their historical demand variance $\sigma_c^2$.

$$
\mathrm{sMSE}=\frac{1}{40\cdot90}
\sum_{(c,t)\in\mathrm{test}}
\frac{\ell_N(c,t)}{\sigma_c^2}
$$
