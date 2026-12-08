# Large-$T$ ($T = 512$) LDS prediction and linear operator recovery

Opened 2026-12-07. This collection evaluates scaled-down Transformer++ models (`L = 4`, fixed `SwiGLU = 384`, `d ∈ {64, 128, 256}` × `H ∈ {1, 2, 4}` with `d_K = d_V = d / H`, RoPE `theta = 10000`, QK RMSNorm with learned per-head scale, `transformer_truncated_reference` init) on long-horizon LDS prediction (`T = 512`, `30,000` updates of `32` fresh sequences, `lr = 1e-3 → 1e-5`, seeds `11` and `23`), paired with `T = 256` and committed `T = 64` runs at `(d = 64, H = 1)` and `(d = 256, H = 4)` for horizon scaling (`104` runs total). [Study method and launch commands](../../../experiments/bottom_up/README.md#continuous-state-tracking-lds-and-in-context-regression) · [Run selection](selection.yaml) · [Per-run summary](summary.csv)

## Findings

All 104 runs completed cleanly with zero numerical failures. For each validation-best checkpoint, [eval_lds_operator.py](../../../experiments/bottom_up/eval_lds_operator.py) evaluates excess MSE above the true noiseless dynamics $r Q x_t$ over the last $T / 2$ steps and fits an unregularized, no-intercept OLS matrix $\hat{A}$ on the final 32 predicted pairs $(x_t, \hat{x}_{t+1})$ per sequence (256 held-out sequences) to measure linearity $R^2$ and relative Frobenius error $\|\hat{A} - A\|_F / \|A\|_F$ ($A = r Q$):

- **All four mechanisms approach the noise floor as $T$ grows (`64 → 256 → 512`):** At `d = 256, H = 4`, excess MSE drops ~8× across all mechanisms (`~0.0046 → 0.00055–0.00061`), recovering $A = r Q$ to **`2.10%–2.30%`** relative Frobenius error with **`R² ≥ 0.99996`**.
- **Single-head (`H = 1`) polynomial advantage at `T = 512`:** At `d = 64, H = 1`, `static` (`0.0461`, excess `0.0013`, `3.53%` Frob) and `query` (`0.0465`, excess `0.0017`, `3.93%` Frob) cut excess MSE roughly in half relative to `softmax` (`0.0475`, excess `0.0027`, `4.40%` Frob) and `exp` (`0.0478`, excess `0.0030`, `4.58%` Frob), with `R² = 0.9998`. A similar polynomial lead holds at `d = 128, H = 1` (`3.30%–3.42%` vs `3.94%–3.99%`).
- **Multi-head (`H ≥ 2`) convergence:** With two or four heads, all four mechanisms reach `R² ≥ 0.9998` and recover $A = r Q$ within `2.1%–4.1%` Frobenius error, with `softmax` and `exp` slightly ahead of polynomials across all six `H ≥ 2` cells.
- **Limitations:** Two seeds (`11`, `23`) per coordinate; `d = 64, H = 1` shows noticeable seed variance for `exp` and `softmax` at `T = 512` (`~3.1%` vs `~5.9%` Frobenius error across the two seeds).

## Figures

- [lds_t512.png](lds_t512.png) — `3 × 3` `(d × H)` held-out late MSE learning curves at `T = 512` (`5k..30k` updates).
- [lds_horizon_scaling.png](lds_horizon_scaling.png) — Excess MSE above $r Q x_t$ vs. horizon `T ∈ {64, 256, 512}` at `(d = 64, H = 1)` and `(d = 256, H = 4)`.

## Regeneration

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/bottom_up/lds_t512
scaffolds/transformer/.venv/bin/python -m results.bottom_up.lds_t512.summarize
scaffolds/transformer/.venv/bin/python -m pytest -q results/bottom_up/lds_t512/tests/test_summary_lds_t512.py
```
