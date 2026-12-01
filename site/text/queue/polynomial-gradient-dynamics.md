### Polynomial gradient dynamics

How do attention coefficients and the backbone adapt to each other during training? These Transformer++ diagnostics use degree eight and $d_K=64$. [Runs and measurements](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/staging/polynomial_gradient_dynamics)

#### First-token gradient diagnostics submitted on November 30

Four degree-eight models start with the same attention weight $T_4(s/2)^2$. A fifth repeats raw SoS from its original Taylor initialization. Every update counts first-token heads below the RMSNorm floor. Sampled batches measure how the loss responds to the coefficients on those tokens.

- Raw SoS, original Taylor initialization · [r5ce4f8cdef39](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/r5ce4f8cdef39) · Kennel 22090
- Single squared quartic · [rce5856ce950a](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/rce5856ce950a) · Kennel 22091
- Sum of two query polynomials · [r1890858c00ff](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/r1890858c00ff) · Kennel 22092
- Direct query polynomial · [r119a33436bf9](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/r119a33436bf9) · Kennel 22093
- Raw sum of two squares · [rfa23b02c0d63](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/rfa23b02c0d63) · Kennel 22094

#### Finished

- **One-key cancellation in the static model** (`r5598c4889939`). At updates 1,676 and 4,279, one first-position query supplied **98.60%** and **99.99%** of the absolute gradient for the affected coefficient. At both queries the polynomial weight nearly vanished, taking the head output below the RMSNorm stabilization scale. [Replay measurements](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/runs/r5598c4889939)

- **Contribution of negative attention weights** (`r2b0b5f27937c`). On 32 matched held-out sequences, removing negative weights at step 2,000 changed the normalized head output by **5.78%** on average with trainable coefficients and **3.11%** with frozen coefficients. Changes exceeded 10% for **10.34%** and **5.69%** of query/head outputs, respectively. [Measurements](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/staging/polynomial_gradient_dynamics)
- **Freeze or continue learning the static coefficients.** From the same step-500 checkpoint, continuing to train all parameters (`r3c1d740f28d1`) reached **19.83580** validation PPL at step 2,000. Freezing the learned coefficients and training everything else (`r8111c7eda7d3`) reached **19.84958**. Both arms reached their best validation PPL on that final update. [Train all parameters](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/a7ececb182634f5bb3bdbca73c8d50ad) · [Freeze coefficients](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/443da0437f424047aae769a5449ecae4)
- **Exponential prefactor with a query-conditioned sum of squares** (`r11215998f5f6`). The gradient diagnostic reached best validation PPL **14.046** at step 7,500. The original reached **14.001** at the same step. [Diagnostic on W&B](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/b1ecbc8cc042446fbcb540a4357b38a1)
- **Query-conditioned tanh coefficients** (`r1422e8000207`). Recorded coefficient gradients and optimizer updates. Best validation PPL **14.313**.
- **Learned static coefficients** (`r6f55fe172f41`). Best validation PPL **14.352**. At a fixed score of −4, the median weight began at +0.53 and ended at −2.40 in this run and −2.19 in the original. [Weight trajectories](https://github.com/rafaelhanashiro/functional-memory/blob/main/experiments/transformer_pp/staging/polynomial_gradient_dynamics/negative_score_trajectories.png)
- **Taylor reset** (`ra4d05272d53c`). On the original learned-static checkpoint, resetting only its coefficients to Taylor raised PPL from **14.294 to 15.532**. Loss rose on all 4,864 packed validation sequences. The separately trained Taylor checkpoint scored **14.218** on the same text.
