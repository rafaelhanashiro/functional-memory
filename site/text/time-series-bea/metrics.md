**Point MASE ratio** measures the accuracy of the point forecast. For each forecast origin, we scale absolute errors by the average absolute seasonal difference in the observed history. We average the scaled errors over valid forecast positions in that configuration, then divide by the Seasonal Naive model’s MASE on the same configuration. A ratio of 0.8 means 20% lower error than Seasonal Naive.

**Median MASE ratio** uses the same calculation with the predicted 0.5 quantile. The model learns the median and the point estimate through separate outputs, so they can differ.

**Weighted quantile loss (WQL)** scores all nine predicted quantiles. For each quantile we sum pinball losses over observed targets and divide by the sum of absolute target values. WQL is twice the average of those nine quantities. We report it directly, without dividing by a baseline.

**Aggregation.** We take the geometric mean of each metric across configurations, weighting each configuration equally. The choice matters for WQL. TPA (L2) narrowly leads MoS under the geometric mean. Under the arithmetic mean, MoS leads with 0.228552 against 0.229505 for TPA (L2).

**Change and wins.** For the selected metric, change is $100\,(\mathrm{score}/\mathrm{reference}-1)$ percent. A negative change means lower error. A win is a configuration where the model has a strictly lower score than the reference.
