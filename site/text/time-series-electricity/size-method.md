For each training seed $s$, we subtract the polynomial model’s test sMSE from the reference model’s, giving $d_s$. We report the mean difference and its two-sided 95% Student interval as percentages of the observed reference mean $\bar b$.

$$
\frac{100}{\bar b}\left(\bar d \pm t_{0.975,n-1}\frac{\mathrm{SD}(d)}{\sqrt{n}}\right)
$$

The 0.87M and 6.9M comparisons use seeds 11, 23, 37, 53 and 71. At 23M we use 11, 23, 37, 101, 103, 107, 109, 113, 127 and 131. The [run list](data/electricity-runs.csv) identifies each forecast.

An interval crossing zero leaves the direction uncertain. These intervals measure seed variation on the same customers. They do not account for new customers, testing multiple pairs or choosing the lowest means after seeing the results.
