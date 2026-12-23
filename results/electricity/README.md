# Electricity forecasting

Does polynomial attention improve four-day forecasts for unseen customers?
**The best polynomial and the best baseline differ by less than 0.4% at each size.**
All three paired intervals include zero. The clearest advantage appears against
fixed linear attention and Gated DeltaNet (GDN). Truncated Power Attention (TPA)
with L2 normalization beats both in all 20 matched seed comparisons across
the three sizes.

## Model size

The [selection](selection.yaml) includes 180 direct forecasts and one standalone
Ridge fit. For each model size we compare the lowest mean test sMSE among Query
(degree 4 or 8), SoS (degree 4 or 8) and TPA (L2) with the lowest among
Softmax, Exp, fixed linear and GDN. Lower sMSE is better. A positive reduction
favors the polynomial. The last column counts seeds on which it scores lower.

<!-- comparison -->
| Budget | Best polynomial | sMSE | Best baseline | sMSE | Reduction | 95% interval | Seeds won |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 0.87M | TPA (L2) | 0.141139 | Softmax | 0.141656 | +0.37% | [-0.77%, +1.51%] | 2/5 |
| 6.9M | Query (<var>m</var> = 8) | 0.139712 | Exp | 0.139269 | -0.32% | [-1.10%, +0.46%] | 2/5 |
| 23M | SoS (<var>m</var> = 4) | 0.139416 | Exp | 0.139892 | +0.34% | [-0.60%, +1.29%] | 5/10 |

Standalone Ridge scores 0.146361 with the same 336 hours of history.
<!-- /comparison -->

Each model sees 336 hours of history and predicts 96 hours. We train the nine
neural models for 10,000 updates, supervise every patch and score the last
patch's forecast. We use the constant input coordinate and 2, 4 or 6 heads
as the model grows. We select the checkpoint with the lowest validation sMSE,
breaking ties in favor of the earlier step. On the 40 unseen test customers,
we divide each customer's MSE by the population variance of that customer's
scored targets and average the ratios equally.

We subtract the polynomial's sMSE from the baseline's within each seed.
The reduction and two-sided 95% Student's t interval express these paired differences
as percentages of the baseline mean. They capture variation over training seeds
on fixed customers. They do not account for sampling other customers, testing
multiple comparisons or choosing the leaders after seeing the results.

## Full results and reproduction

The [study](../../experiments/electricity/README.md) describes the protocol.
The [main run list](../../site/data/electricity-runs.csv) identifies the
[model-size and head-count](https://rafaelhanashiro.github.io/functional-memory/time-series-electricity.html#results),
[forecast-day](https://rafaelhanashiro.github.io/functional-memory/time-series-electricity.html#horizon)
and [constant-coordinate](https://rafaelhanashiro.github.io/functional-memory/time-series-electricity.html#stability)
comparisons. The [ablation run list](../../site/data/electricity-ablations.csv)
identifies the [additional experiments](https://rafaelhanashiro.github.io/functional-memory/time-series-electricity.html#ablations).
The lists overlap. The website also includes TPA (L1) alongside the nine models
in this selection. Tables flag numerical failures and require all paired seeds
for a mean. The [site instructions](../../site/README.md) describe how to
regenerate those tables.

From the repository root, regenerate this comparison and check that its selected
runs and numbers agree with the website.

```bash
python -m results.electricity.report
python -m pytest results/electricity/tests
```
