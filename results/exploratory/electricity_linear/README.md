# How much does the attention rule matter for Electricity forecasting?

Opened 2026-12-17 · Exploratory

Does learning an intercept or making polynomial coefficients depend on
the query improve on the fixed score \(p(s)=s\)? How do these forecasts
compare with exponential attention and the native FLA implementation of
Gated DeltaNet (GDN) at similar parameter counts? Does starting from a
ridge forecast change the answer?

## Status and open decision

The [previous experiment](../electricity_horizon/README.md) found that
ridge correction gave the clearest improvement at the smallest scale.
The 450 new runs extend the comparison to four simpler polynomial rules
and GDN. Estimates for these variants are pending. The open decision
is whether any advantage over fixed linear attention is consistent
across heads, sizes and prediction modes and warrants replication on
another dataset.

## Runs and controls

The [Electricity study](../../../experiments/electricity/README.md)
uses 42 patches of eight hours each. Every causal patch predicts the next
96 hours in training. At evaluation the final patch feeds a forecast for
all 96 leads. None of these models use the forecast day to condition
attention. Each predicts directly or adds a correction to a frozen ridge
forecast fitted to training data.

| Variant | Forecast model | Source |
| --- | --- | --- |
| `linear` | Fixed \(p(s)=s\) | New |
| `affine` | Learned static \(p(s)=a_0+a_1s\) | New |
| `query1` | Query-dependent degree 1 | New |
| `query2` | Query-dependent degree 2 | New |
| `gdn` | Native FLA Gated DeltaNet | New |
| `exp_base` | Exponential attention | Horizon controls |
| `poly_base` | Query-dependent degree 4 | Horizon controls |

The six dot-product variants use unnormalized attention with per-head
RMSNorm on its output. GDN keeps its reference gates, short convolutions
and recurrent state update. It uses FLA commit
`516143e31fce09925e6c39ac37148444bad176c4`. This compares complete
architectures. GDN uses PyTorch with bfloat16 and the dot-product
runs use JAX with float32. The optimizer implementation, work per update
and hidden and per-head dimensions can differ. At the largest budget,
16 layers of width 320 keep one GDN head within the kernel's key
dimension limit while matching the parameter count approximately.

| Approximate budget | Dot-product layers × width | GDN layers × width | GDN feedforward width | GDN total key dimension | Peak rate |
| --- | --- | --- | ---: | ---: | ---: |
| 0.87M | 4 × 128 | 4 × 128 | 296 | 96 | 0.001 |
| 6.9M | 8 × 256 | 8 × 256 | 600 | 192 | 0.0001 |
| 23M | 12 × 384 | 16 × 320 | 848 | 240 | 0.0001 |

Each variant has 90 runs across three budgets, direct and residual
prediction, one, two and four heads, and seeds 11, 23, 37, 53 and 71.
The [selection](selection.yaml) pairs the 450 new runs with exactly
180 base controls from the original [small](../electricity_horizon/selection.yaml)
and [larger](../electricity_horizon/selection_scaled.yaml) selections.
Each run trains for 10,000 updates with batch size 64. The checkpoint
with lowest validation MSE among 20 evaluations supplies the test
forecast, taking the earliest in case of ties.

## Reading the report

Standardized test MSE averages over 40 unseen customers, each with 90 disjoint
96-hour targets on the 336-hour context panel. Day 1 covers leads
1–24, day 2 leads 25–48 and so on. Lower MSE is better.

- `summary.csv` gives each cell's run IDs in seed order, actual shape,
  precision and parameter count, test MSE and its sample standard deviation
  across seeds, daily MSE, mean best step, and mean best and terminal
  validation MSE separately. `mean_block_seconds` averages the sum of
  logged training and validation block times per run. GPU types come
  from the final attempt. Warm-up, GPU type and training software may
  differ, so timings give only a rough cost comparison. Ridge weight
  hashes are listed for residual models. The earlier report documents
  rounding differences across CPU types for the same fit.
- `paired.csv` gives all pairwise differences within each budget,
  head count and prediction mode, plus residual minus direct for each
  variant. Differences are A − B. A negative value favors A.
  Percentages use B as the denominator. Win counts give the number of
  seeds and customers with a strictly negative mean difference after
  averaging over the other axis.
- `pooled.csv` averages each arm over head counts with equal weight.
  The rows with `mode=all` average over both prediction modes too.
- `interactions.csv` compares the effect of ridge correction across
  variants for each head count and averaged over heads. Here the arm
  means are residual minus direct. A negative difference means that
  ridge correction helped A more than B.

Each comparison uses the same 10,000 paired bootstrap draws. Each
draw resamples five seeds and 40 customers independently with replacement,
preserving the same seed and customer weights across settings. The 95%
intervals are the 2.5th and 97.5th percentiles of the differences.
They describe uncertainty conditional on this split, omit variation
over test periods, and have no multiple-comparison adjustment. A cell
with a numerical failure lists the failed IDs and omits cell estimates.
All comparisons using that cell remain marked incomplete.

## Reproduction

From the worktree root with the locked environment active, use
`python -m results.exploratory.electricity_linear.report --status`
to check the grid. Once every outcome is terminal, refresh the pins
and generate the tables.

```sh
python -m scaffolds.records refresh results/exploratory/electricity_linear
OPENBLAS_NUM_THREADS=1 python -m results.exploratory.electricity_linear.report
```

The one-time selection command is
`python -m results.exploratory.electricity_linear.report --select /path/to/ids.txt`.
It takes exactly the 450 new run IDs, one per line, verifies the existing
controls against their source pins and refuses to overwrite a selection.
