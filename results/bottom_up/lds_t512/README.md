# Large-$T$ ($T = 512$) LDS prediction and linear operator recovery

Opened 2026-12-07. This collection evaluates scaled-down Transformer++ models (`L = 4`, fixed `SwiGLU = 384`, `d ∈ {64, 128, 256}` × `H ∈ {1, 2, 4}` with `d_K = d_V = d / H`, RoPE `theta = 10000`, QK RMSNorm with learned per-head scale, `transformer_truncated_reference` init) on long-horizon LDS prediction (`T = 512`, `30,000` updates of `32` fresh sequences, `lr = 1e-3 → 1e-5`, 5 seeds `11, 23, 37, 53, 71`), paired with matched `T = 256` and `T = 64` runs at `(d = 64, H = 1)` and `(d = 256, H = 4)` for horizon scaling (`260` runs total). [Study method and launch commands](../../../experiments/bottom_up/README.md#continuous-state-tracking-lds-and-in-context-regression) · [Run selection](selection.yaml) · [Per-run summary](summary.csv)

## Findings

All 260 runs completed cleanly with zero numerical failures and zero stuck seeds. For each validation-best checkpoint, [eval_lds_operator.py](../../../experiments/bottom_up/eval_lds_operator.py) evaluates excess MSE above the true noiseless dynamics $r Q x_t$ over the last $T / 2$ steps and fits an unregularized, no-intercept OLS matrix $\hat{A}$ on the final 32 predicted pairs $(x_t, \hat{x}_{t+1})$ per sequence (256 held-out sequences) to measure linearity $R^2$ and relative Frobenius error $\|\hat{A} - A\|_F / \|A\|_F$ ($A = r Q$):

- **All four mechanisms approach the noise floor as $T$ grows (`64 → 256 → 512`):** At `d = 256, H = 4`, 5-seed mean excess MSE drops ~8× across all mechanisms (`0.0045–0.0047 → 0.0005–0.0006`), recovering $A = r Q$ linearly to **`2.09%–2.38%`** relative Frobenius error with **`R² = 1.0000`**.
- **Single-head (`H = 1`) polynomial advantage at `T = 512`:** At `d = 64, H = 1`, `static` (`0.0462`, excess `0.0015`, `3.76%` Frob) and `query` (`0.0464`, excess `0.0017`, `3.93%` Frob) outperform `softmax` (`0.0470`, excess `0.0022`, `4.09%` Frob) and `exp` (`0.0475`, excess `0.0027`, `4.42%` Frob) on 5-seed mean, with `R² = 0.9998`; `static` also leads at `d = 128, H = 1` (`0.0460`, excess `0.0012`, `3.34%` Frob vs `softmax` `0.0463` / `query` and `exp` `0.0468`). At `d = 256, H = 1`, `softmax` (`0.0462`, `3.28%` Frob) edges `static` (`0.0463`) and `query` (`0.0464`), while `exp` lags (`0.0479`, `4.96%` Frob).
- **Multi-head (`H ≥ 2`) convergence:** With two or four heads, all four mechanisms reach `R² ≥ 0.9996` and recover $A = r Q$ within `2.09%–4.35%` Frobenius error, with `softmax` and `exp` slightly ahead of polynomials across all six `H ≥ 2` cells.
- **Limitations:** Five seeds (`11, 23, 37, 53, 71`) per coordinate; at `d = 64, H = 1`, `exp` and `softmax` have occasional slower seeds that pull their 5-seed means above their medians (`0.0460–0.0462`).

## Figures

- [lds_t512.png](lds_t512.png) — `3 × 3` `(d × H)` held-out late MSE learning curves at `T = 512` (`5k..30k` updates).
- [lds_horizon_scaling.png](lds_horizon_scaling.png) — Excess MSE above $r Q x_t$ vs. horizon `T ∈ {64, 256, 512}` at `(d = 64, H = 1)` and `(d = 256, H = 4)`.

## Regeneration

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/bottom_up/lds_t512
scaffolds/transformer/.venv/bin/python -m results.bottom_up.lds_t512.summarize
scaffolds/transformer/.venv/bin/python -m pytest -q results/bottom_up/lds_t512/tests/test_summary_lds_t512.py
```
