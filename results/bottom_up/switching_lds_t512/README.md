# Large-$T$ ($T = 512$) switching-LDS prediction and per-regime operator recovery

Opened 2026-12-08. This collection mirrors [lds_t512](../lds_t512/README.md) on `switching_lds` ($x_{t+1} = r Q_{\pm} x_t + w_t$ switching between two random orthogonal matrices $Q_+, Q_- \in O(8)$ across a random hyperplane $u^\top x_t = 0$): scaled-down Transformer++ models (`L = 4`, fixed `SwiGLU = 384`, `d ∈ {64, 128, 256}` × `H ∈ {1, 2, 4}` with `d_K = d_V = d / H`, RoPE `theta = 10000`, QK RMSNorm with learned per-head scale, `transformer_truncated_reference` init) trained at `T = 512` (`30,000` updates of `32` fresh sequences, `lr = 1e-3 → 1e-5`, seeds `11` and `23`), paired with `T = 256` and committed `T = 64` runs at `(d = 64, H = 1)` and `(d = 256, H = 4)` for horizon scaling (`104` runs total). [Study method and launch commands](../../../experiments/bottom_up/README.md#continuous-state-tracking-lds-and-in-context-regression) · [Run selection](selection.yaml) · [Per-run summary](summary.csv)

## Findings

All 104 runs completed cleanly with zero numerical failures. For each validation-best checkpoint, [eval_lds_operator.py](../../../experiments/bottom_up/eval_lds_operator.py) evaluates excess MSE above the true noiseless switching dynamics $r Q_{\pm} x_t$ over the last $T / 2$ steps and fits separate unregularized, no-intercept OLS matrices $\hat{A}_+$ and $\hat{A}_-$ on up to the final 32 late predicted pairs $(x_t, \hat{x}_{t+1})$ in each half-space ($u^\top x_t \ge 0$ and $u^\top x_t < 0$, requiring at least 16 late visits per half-space: `509 / 512` half-spaces across 256 held-out sequences at `T = 512`) to measure per-regime linearity $R^2$ and relative Frobenius error $\|\hat{A}_{\pm} - r Q_{\pm}\|_F / \|r Q_{\pm}\|_F$:

- **Polynomials win 8 of 9 `(d, H)` cells at `T = 512`:** `static` and `query` degree-4 polynomials achieve the lowest held-out late MSE and per-regime Frobenius error across all `H = 1` and `H = 2` cells as well as `(d = 64, H = 4)` and `(d = 128, H = 4)`. At `d = 64, H = 1`, `query` (`0.1707`, `33.12%` Frob) and `static` (`0.1737`, `33.75%` Frob) substantially outperform `softmax` (`0.2037`, `38.99%`) and `exp` (`0.2502`, `45.46%`).
- **Best overall recovery at `d = 256, H = 4`:** `exp` (`0.0982`, excess `0.0526`, `R² = 0.9662`, `18.40%` Frob), `static` (`0.1017`, excess `0.0564`, `R² = 0.9644`, `19.17%` Frob), and `query` (`0.1034`, excess `0.0581`, `R² = 0.9633`, `19.54%` Frob) all strongly outperform `softmax` (`0.1346`, excess `0.0894`, `R² = 0.9454`, `25.53%` Frob). `softmax` wins `0 / 9` cells across the entire 2D grid.
- **Horizon scaling (`T = 64 → 256 → 512`):** Excess MSE falls 3–4× from `T = 64` to `T = 512` for polynomials and `exp` (`0.326 → 0.124–0.127` for poly at `d = 64, H = 1`; `0.165–0.214 → 0.0526–0.0581` at `d = 256, H = 4`), whereas `softmax` flattens out between `T = 256` and `T = 512` at `d = 256, H = 4` (`0.0990 → 0.0894`).
- **Piecewise-linear per-regime structure:** Per-regime linearity $R^2$ ranges from `0.920` at narrow shapes up to `0.966` at `d = 256, H = 4`, showing that the trained models learn predominantly linear dynamics within each half-space while still leaving a larger gap to the `0.0444` noise floor than on single-regime LDS.
- **Limitations:** Two seeds (`11`, `23`) per coordinate; `exp` shows larger seed-to-seed variance at `H = 1` (`0.221–0.234` vs `0.172–0.178` excess MSE across seeds `11` and `23`).

## Figures

- [switching_lds_t512.png](switching_lds_t512.png) — `3 × 3` `(d × H)` held-out late MSE learning curves at `T = 512` (`5k..30k` updates).
- [switching_lds_horizon_scaling.png](switching_lds_horizon_scaling.png) — Excess MSE above $r Q_{\pm} x_t$ vs. horizon `T ∈ {64, 256, 512}` at `(d = 64, H = 1)` and `(d = 256, H = 4)`.

## Regeneration

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/bottom_up/switching_lds_t512
scaffolds/transformer/.venv/bin/python -m results.bottom_up.switching_lds_t512.summarize
scaffolds/transformer/.venv/bin/python -m pytest -q results/bottom_up/switching_lds_t512/tests/test_summary_switching_lds_t512.py
```
