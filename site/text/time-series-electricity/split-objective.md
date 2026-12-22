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

**Standardized mean squared error (sMSE).** On validation and test, we score only the final patch’s forecast. For each customer we pool all 96 leads across the [windows in that split](#data). We divide the MSE by the population variance of the observed targets over exactly those same hours, then average the ratios equally across customers.

$$
\begin{aligned}
\mathrm{sMSE}_S
&= \frac{1}{|\mathcal C_S|}\sum_{c\in\mathcal C_S}
\frac{\mathrm{MSE}_{c,S}}{\operatorname{Var}(y_{c,S})} \\
&= 1-\frac{1}{|\mathcal C_S|}\sum_{c\in\mathcal C_S}R^2_{c,S}
\end{aligned}
$$

For split $S$, $\mathcal C_S$ is the set of customers with nonzero target variance and $y_{c,S}$ contains customer $c$’s scored targets. Under this protocol, **an sMSE of 0.12 corresponds to an average $R^2$ of 0.88**.

> [!note]- What if a customer’s demand is constant?
> The standardized score is undefined when the target variance is zero. We report raw MSE separately for that customer and omit them from $\mathcal C_S$. All 40 unseen test customers qualify. In the separate test on training customers, T183 had zero demand throughout 2014, so 240 of 241 customers qualify.
