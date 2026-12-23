Ridge predicts the 96 future readings directly from a history $X$ of length $L$ with mean $\mu$.

$$
\hat y=\mu\mathbf 1_{96}+W_L(X-\mu\mathbf 1_L)
$$

We fit a separate matrix on 640,000 sampled windows for each $L\in\{96,192,336\}$, weighting each window by the inverse of its customer’s training variance. Validation selects the penalty for each history length. At 336 hours, $\lambda=10^{-3}$ gives **0.146361** test sMSE.
