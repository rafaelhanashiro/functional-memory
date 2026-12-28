For each observed target, we add the Huber loss on the point forecast ($\delta=5$) to twice the average pinball loss over the nine quantiles. We average over valid pairs of forecast origins and targets.

We divide errors by the larger of the history and full training window standard deviations. The full window includes the training targets and only sets the loss scale. The model uses history statistics alone to produce forecasts.

Each model saw the same 50,000 batches of 32 sampled windows (seed 11). We used AdamW with $\beta=(0.9,0.95)$, weight decay 0.01 and gradient clipping at 1. The learning rate rose linearly to $3\times10^{-4}$ over 2,500 updates, then followed a cosine schedule down to $3\times10^{-5}$. All six models used fused attention kernels.
