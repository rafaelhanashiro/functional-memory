**Training loss.** For customer $c$, let $\sigma^2_{c,\mathrm{train}}$ be the population variance of all 15,360 training readings. We divide each patch’s mean squared error by this variance, then average over patches and sampled windows.

$$
\begin{aligned}
\ell_i(c,t) &= \frac{1}{H}\|\hat y_i-y_i\|_2^2 \\
\mathcal L(\theta) &= \mathbb E_{c,t}\!\left[
\frac{1}{N}\sum_{i=1}^N \frac{\ell_i(c,t)}{\sigma^2_{c,\mathrm{train}}}
\right]
\end{aligned}
$$

The model sees only the history available at each patch. We use the full training variance only to weight errors.

**Training schedule.** For each of 10,000 updates, we sample 64 windows uniformly at random with replacement. In the [main comparisons](#results), the peak learning rate is $10^{-3}$ at 0.87M and $10^{-4}$ at 6.9M and 23M. We validate every 500 updates and select the earliest checkpoint with the lowest validation sMSE. The [ablations](#ablations) also test other rates and a longer schedule.

**Standardized mean squared error (sMSE).** For each window in the [validation or test split](#data) $S$, we score only the final patch’s 96-hour forecast.

For customer $c$, we collect all hourly predictions in $\hat y_c$ and the corresponding readings in $y_c$. The 22 validation windows give $22\times 96=2{,}112$ entries per vector. We divide the customer’s MSE by the population variance of those readings.

$$
\mathrm{sMSE}_c
=\frac{\mathrm{MSE}(\hat y_c,y_c)}{\operatorname{Var}(y_c)}
=1-R_c^2
$$

Let $\mathcal C_S$ be the set of customers in $S$ with nonzero target variance. The split score is the average of their scores.

$$
\mathrm{sMSE}_S
=\frac{1}{|\mathcal C_S|}\sum_{c\in\mathcal C_S}\mathrm{sMSE}_c
$$

> [!note]- What if a customer’s demand is constant?
> The standardized score is undefined when the target variance is zero. We report raw MSE separately for that customer and omit them from $\mathcal C_S$. All 40 unseen test customers qualify. In the separate test on training customers, T183 had zero demand throughout 2014, so 240 of 241 customers qualify.
