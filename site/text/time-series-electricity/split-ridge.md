Ridge predicts all $H=96$ hours directly from the available history. We fit a separate matrix $W_L$ for each test context length $L\in\{96,192,336\}$. For a history $x$ with mean $\mu$, the forecast is

$$
\hat y = \mu\mathbf 1_H + W_L(x-\mu\mathbf 1_L).
$$

We fit each matrix on 640,000 sampled training windows with an $\ell_2$ penalty. Under the [new protocol](#training), each window’s weight is the inverse of its customer’s training variance. Validation selects the penalty separately for each context length. At $L=336$, validation selected $\lambda=10^{-3}$ under the new protocol and $10^{-4}$ for the earlier results shown here.
