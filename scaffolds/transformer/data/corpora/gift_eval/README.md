# GIFT-Eval

This benchmark is reserved for zero-shot evaluation. It uses 55 Arrow files
from [Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval/tree/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0)
and the [published Seasonal Naive table](https://github.com/SalesforceAIResearch/gift-eval/blob/a02eb18a8bd499d8005b72db42d0ccc8929d776f/results/Seasonal_Naive/all_results.csv).
The table fixes all 97 configuration IDs, domain labels and baseline metrics.
The manifest pins every input by SHA256. The Arrow files retain the original
directory names. Unused caches and duplicate data are omitted.

From the worktree root, use the study environment and a directory outside Git.

```bash
export GIFT_EVAL=/data/cl/u/rafah/home/datasets/time_series_bea/gift_eval
PY=scaffolds/transformer/.venv/bin/python
$PY -m experiments.time_series_bea.gift --root "$GIFT_EVAL"
$PY -m pytest -q experiments/time_series_bea/tests/test_gift.py
```

To verify the manifest against upstream metadata, run

```bash
$PY -m scaffolds.transformer.data.corpora.gift_eval.prepare | cmp - scaffolds/transformer/data/corpora/gift_eval/manifest.json
```

## Protocol

The [official splits](https://github.com/SalesforceAIResearch/gift-eval/blob/a02eb18a8bd499d8005b72db42d0ccc8929d776f/src/gift_eval/data.py)
give 55 short, 21 medium and 21 long configurations across seven domains.
Each variate is an independent target. For a forecast length H, take the last
W consecutive nonoverlapping blocks of H observations, using all elapsed
observations as history at each origin. W is one for M4 and otherwise the
ceiling of 10% of the shortest series length divided by H, capped at 20.
There are 371,330 such univariate forecasts. Within an origin, forecasts
longer than 128 steps roll forward using point predictions alone. Left padding
and missing observations are masked. Optional length bucketing discards only
excess left padding, reserving room for forecast feedback.

[Seasonal error](https://github.com/awslabs/gluonts/blob/v0.15.1/src/gluonts/ev/ts_stats.py)
is the average absolute seasonal difference over finite pairs in the entire
history at that origin, even when the model sees a shorter context.
[Seasonal lags](https://github.com/awslabs/gluonts/blob/v0.15.1/src/gluonts/time_feature/seasonality.py)
are in observation units. Daily and weekly series both use lag one. Invalid
labels are omitted throughout. As with masked GluonTS division, targets whose
scale is zero or undefined contribute to WQL only. The MASE of a configuration
averages scaled absolute errors over valid forecast positions. The point and
median columns use the point output and the 0.5 quantile respectively. The
published Seasonal Naive MASE divides each before taking the geometric mean
across configurations. The optional real-data test reproduces the published
baseline for each configuration.

For each configuration, WQL is twice the mean over nine quantiles of the sum of
pinball losses divided by the sum of absolute labels. The supplied dashboard
does not specify how it pools WQL across configurations. We return the
geometric mean of raw WQL (`wql`), the arithmetic mean (`wql_arithmetic`), and
the geometric mean relative to published Seasonal Naive WQL (`wql_ratio`).
Point MASE is an additional measure alongside the median MASE normally used
for quantile forecasts. Per-domain aggregates use the same rules.
