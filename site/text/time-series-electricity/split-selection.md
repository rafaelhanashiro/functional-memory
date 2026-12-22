The three comparisons cover **1,107 distinct direct forecasts**. The [run list](data/electricity-runs.csv) records the selected IDs by seed, including controls and the separate stability and training comparisons.

| Comparison | Runs | Heads | Seeds |
| --- | ---: | --- | --- |
| Model size | 81 | 2, 4, 6 by size | 11, 23, 37 |
| Head count | 405 | 1, 2, 4 at each size | 11, 23, 37, 53, 71 |
| Forecast day | 675 | 1, 2, 4 at each size | 11, 23, 37, 53, 71 |

The first two comparisons share 54 runs. The forecast-day comparison reuses 360 head-count runs as controls. All 1,107 runs have complete test scores. One SoS 8 control reached its Slurm time limit after recording its verified evaluation.

The peak learning rate is $10^{-3}$ at 0.87M and $10^{-4}$ at both larger sizes. The budgets are approximate. Native GDN uses FLA with BF16 autocast. The Transformer++ variants use FP32.
