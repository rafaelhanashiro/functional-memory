# How does an exponential change what a query polynomial learns?

Opened 2026-12-01. These Transformer++ runs use degree-eight query-dependent polynomial coefficients, the 15-layer width-896 model, and key width 64. The residual polynomial starts at zero. With its constant fixed at zero, the network learns degrees 1 through 8. With its constant learned, the network also learns degree 0.

![Median attention weight at score −4 and the share of absolute coefficient-bias gradient contributions from negative scores, across training](residual_dynamics.png)

**Both exponential forms start with the same weights.** At score $s=-4$, the initial weight is $e^{-4}=0.0183$. Before update 7,500, the median weight at that score is **−1.108** for $e^s+R_t(s)$ and **+0.012** for $e^s(1+R_t(s))$. Each row of the [probe summary](probe_summary.csv) evaluates the same score on the coefficients of each sampled head and query, then takes the median. Different updates use different batches. Both plotted runs learn the constant.

**Multiplication changes where the coefficient gradients come from.** Write $b_r$ for a stored coefficient bias, $h_t=\partial L/\partial z_t$ for the gradient at the unscaled attention output, and $s_{it}$ for a causal pair's score. That pair contributes $g_{it,r}=(h_t^\top v_i)s_{it}^r/r!$ to $\partial L/\partial b_r$ in the additive model. Multiplication gives the additional factor $e^{s_{it}}$. The second panel plots $\sum_{s_{it}<0,r}|g_{it,r}| / \sum_{i,t,r}|g_{it,r}|$, pooling layers, heads, and sampled sequences. Taking the absolute value before summing preserves contributions that would cancel in the signed parameter gradient. At update 7,500, negative scores account for 47.3% of sampled causal pairs with addition and 47.0% with multiplication. Their shares of absolute bias-gradient contributions are **37.6%** and **0.27%**, respectively.

Fourteen scheduled probes use the first two sequences of their update's training batch, 16 query positions spanning the sequence, every causal key, and all heads of layers 0, 1, 7, and 14. These are pre-update measurements, with initialization recorded at update 1. They describe sampled training gradients and weight functions. They do not establish how much negative-score suppression causes the performance gap.

## Validation perplexity

Each cell gives validation-best PPL at step 7,500 followed by terminal PPL at step 7,570. $T_8$ is the degree-eight Taylor expansion of $e^s$. All six runs use one seed. The effect of learning the constant changes sign across forms. [Full-precision results and run IDs](perplexity.csv)

| Weight function | Fixed residual constant | Learned residual constant |
| --- | ---: | ---: |
| $T_8(s)+R_t(s)$ | 14.3049 / 14.3092 | 14.3386 / 14.3431 |
| $e^s+R_t(s)$ | 14.2445 / 14.2494 | 14.2899 / 14.2907 |
| $e^s(1+R_t(s))$ | 14.1978 / 14.2027 | 14.1594 / 14.1642 |

## Reproduction

From the repository root, render the figure from the committed summaries using the Transformer environment.

```bash
python -m experiments.transformer_pp.results.diagnostics.learning_dynamics.query_residual_dynamics.plot
```

To regenerate both CSVs, supply repository roots containing the six original run folders and their retained probes. The command locates the specified IDs, verifies all scientific inputs and each compressed probe against [the selection](selection.yaml), and extracts the two tables. The selection also pins both derived tables. Original probe archives and full training records stay with the runs. The published figure can be regenerated from the committed tables without those archives.

```bash
python -m experiments.transformer_pp.results.diagnostics.learning_dynamics.query_residual_dynamics.plot measure \
    --source-root "$TAYLOR_RUN_ROOT" --source-root "$RESIDUAL_RUN_ROOT"
python -m pytest experiments/transformer_pp/results/diagnostics/learning_dynamics/query_residual_dynamics/tests
```
