# Large-$T$ ($T = 512$) mixed-degree Chebyshev dynamical system

Opened 2026-12-09. This collection mirrors [lds_t512](../lds_t512/README.md) on `mixed_poly_ds` ($x_{t+1} = r\, U_k(W \hat{x}_t) + w_t$ on $\mathbb{R}^4$, where $W \in \mathbb{R}^{4 \times 4}$ has unit-norm rows drawn uniformly on $S^3$, $k \in \{1, 2, 3\}$ is sampled uniformly per sequence and fixed across the trajectory, $U_1(z) = 2z$, $U_2(z) = 4z^2 - 1$, $U_3(z) = 8z^3 - 4z$ are the mutually orthogonal unit-variance Chebyshev polynomials of the second kind on $S^3$, $\hat{x}_t = x_t / \|x_t\|_2$, $r \sim \mathrm{Unif}[0.96, 0.995]$, and $w_t \sim \mathcal{N}(0, (1 - r^2) I_4)$): scaled-down Transformer++ models (`L = 4`, fixed `SwiGLU = 384`, `d ∈ {64, 128, 256}` × `H ∈ {1, 2, 4}` with `d_K = d_V = d / H`, RoPE `theta = 10000`, QK RMSNorm with learned per-head scale, `transformer_truncated_reference` init) trained at `T = 512` (`30,000` updates of `32` fresh sequences, `lr = 1e-3 → 1e-5`, seeds `11` and `23`), paired with matched `T = 64` and `T = 256` runs at `(d = 64, H = 1)` and `(d = 256, H = 4)` for horizon scaling (`104` runs total). [Study method and launch commands](../../../experiments/bottom_up/README.md#continuous-state-tracking-lds-and-in-context-regression) · [Run selection](selection.yaml) · [Per-run summary](summary.csv)

## Findings

All 104 runs completed cleanly with zero numerical failures. For each validation-best checkpoint, [eval_mixed_poly.py](../../../experiments/bottom_up/eval_mixed_poly.py) evaluates exact noiseless excess MSE above $r\, U_k(W \hat{x}_t)$ over the last $T / 2$ steps (overall and per degree `deg 1`, `deg 2`, `deg 3`) on 256 held-out sequences (`seed = 900601`):

- **Query-dependent polynomials win all single-head (`H = 1`) shapes at `T = 512` (3 / 3 cells):** When attention is bottlenecked to one head per layer, `query` achieves the lowest held-out late MSE and excess MSE at every width — `d = 64` (`0.0616`, excess `0.0148` vs. `softmax` `0.0630`, `exp` `0.0631`, `static` `0.0670`), `d = 128` (`0.0603`, excess `0.0140` vs. `softmax` `0.0622`, `static` `0.0633`, `exp` `0.0736`), and `d = 256` (`0.0641`, excess `0.0172` vs. `static` `0.0647`, `softmax` `0.0829`, `exp` `0.1097`). The gain is largest on oscillatory `deg 3` (`0.0726` vs. `0.0813–0.0819` at `d = 64, H = 1`; `0.0742` vs. `0.0800–0.0978` at `d = 128, H = 1`).
- **Query-dependent polynomials win every data-scarce horizon (`T = 64` and `T = 256`) at both shapes:** At `T = 64`, `query` leads strongly at both `d = 64, H = 1` (`0.0880` excess MSE vs. `static` `0.1015`, `softmax` `0.1471`, `exp` `0.1657`) and `d = 256, H = 4` (`0.0402` vs. `static` `0.0492`, `exp` `0.0502`, `softmax` `0.0692`). At `T = 256`, `query` again wins both `(64, 1)` (`0.0255`) and `(256, 4)` (`0.0085`).
- **Multi-head (`H = 2, 4`) at long horizon (`T = 512`):** Adding heads closes the single-head gap as separate heads specialize across degrees; at `d = 256, H = 4`, all four mechanisms approach the `0.0444` noise floor (`exp` `0.0495`, excess `0.0040`; `static` `0.0498`, excess `0.0041`; `query` `0.0509`, excess `0.0051`; `softmax` `0.0519`, excess `0.0063`).
- **Mechanistic check (`d = 64, H = 1, T = 512`):** Both `static` (`99.8%` linear probe accuracy by `L2` on both seeds `re67981a592b7`, `rc28371974740`) and `query` (`98.5%` / `99.2%` by `L2` on `ra83dc7be25a8`, `rc71592e282d3`) identify the sequence degree $k$ in context, but only `query` can adapt its polynomial coefficients in `L2–L3` (`L0–L1` stay static across degrees). Freezing `query`'s dynamic coefficients to 3 per-degree constant vectors preserves most of its advantage (`0.0114 → 0.0137` on `s11`; `0.0181 → 0.0193` on `s23`), while collapsing to 1 global constant knocks excess MSE up to `0.0205` (`+80%`, matching `static s11`'s `0.0212`) and `0.0253` (`+40%`).
- **Limitations:** Two seeds (`11`, `23`) per coordinate; `d = 64, H = 1` shows noticeable seed variance for `query` (`0.0580 / 0.0653`) and `exp` (`0.0597 / 0.0666`), and `exp` at `d = 256, H = 1` exhibits a slow seed (`0.1536` vs. `0.0659`).

## Figures

- [mixed_poly_ds_t512.png](mixed_poly_ds_t512.png) — `3 × 3` `(d × H)` held-out late MSE learning curves at `T = 512` (`5k..30k` updates).
- [mixed_poly_ds_horizon_scaling.png](mixed_poly_ds_horizon_scaling.png) — Excess MSE above $r\, U_k(W \hat{x}_t)$ vs. horizon `T ∈ {64, 256, 512}` at `(d = 64, H = 1)` and `(d = 256, H = 4)`.

## Regeneration

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/bottom_up/mixed_poly_ds_t512
scaffolds/transformer/.venv/bin/python -m results.bottom_up.mixed_poly_ds_t512.summarize
scaffolds/transformer/.venv/bin/python -m pytest -q results/bottom_up/mixed_poly_ds_t512/tests/test_summary_mixed_poly_ds_t512.py
```
