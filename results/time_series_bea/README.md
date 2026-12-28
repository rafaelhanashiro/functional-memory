# Basis Expansion Attention on GIFT-Eval

Does a signed combination of truncated powers improve zero-shot forecasting
over softmax or matched exponential bands? The [study](../../experiments/time_series_bea/README.md)
compares six 20-layer, width-640 decoders trained on the same batches for 50,000
updates with seed 11. Each score uses the terminal weights.

<!-- scores -->
| Attention | Run | Point MASE ratio | vs. softmax | Median MASE ratio | WQL |
| --- | --- | ---: | ---: | ---: | ---: |
| Softmax | r3f65d9412c36 | 0.800885 | — | 0.782869 | 0.141663 |
| Exponential + HeadRMSNorm | re3f625846a54 | 0.801844 | +0.12% | 0.782426 | 0.139962 |
| Mixture of softmaxes (MoS) | rd2257160a3d6 | 0.800830 | -0.01% | 0.782676 | 0.139225 |
| TPA (L1) | r8a04eb1ac667 | 0.799854 | -0.13% | 0.781447 | 0.141407 |
| TPA (L2) | r542ab0fe83cc | 0.801054 | +0.02% | 0.781737 | 0.139143 |
| TPA (geometric L1–L2) | rd44a39912815 | 0.798126 | -0.34% | 0.778468 | 0.139749 |
<!-- scores -->

Lower is better. Each column of scores uses the geometric mean over 97
configurations. Point and median MASE ratios divide the corresponding forecast's
MASE by Seasonal Naive MASE on each configuration. The median is the predicted
0.5 quantile. WQL is the raw weighted quantile loss across nine deciles. The
percentage column compares point MASE ratios.

## What changed

- TPA with learned geometric L1–L2 normalization had the lowest point MASE
  ratio, 0.34% below softmax. It improved on softmax in 50 of 97 configurations.
- TPA with L1 and MoS isolate the effect of using truncated powers in place of
  exponential bands. Both have the same signed readout, two powers and L1
  normalization. TPA with L1 reduced the point MASE ratio by 0.12% relative to
  MoS and increased WQL by 1.57%.
- For WQL, TPA with L2 edged out MoS by 0.06% in the geometric mean. It had
  lower WQL in 48 of 97 configurations. The arithmetic mean favors MoS
  (0.228552) over TPA with L2 (0.229505).

These are small differences from one training seed. Configurations share
datasets and forecast origins, so their win counts describe coverage. They
cannot establish reproducibility across seeds. The pretraining mixture is a
reconstruction, which also limits comparisons with external runs.

## Reproduction

Run from the repository root with the Transformer environment.

```sh
python -m results.time_series_bea.report
python -m pytest -q results/time_series_bea/tests
```

[The selection](selection.yaml) pins the input runs and their scientific files.
The generator checks the complete, matched panel and verifies aggregate scores
against individual configurations. It regenerates this table and the
[website data](../../site/data/time-series-bea.json) for the six models,
seven domains and 97 configurations. No checkpoints or raw datasets are needed.
