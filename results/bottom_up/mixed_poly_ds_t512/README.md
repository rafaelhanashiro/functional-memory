# Large-$T$ ($T = 512$) mixed-degree Chebyshev dynamical system

Opened 2026-12-09. This collection mirrors [lds_t512](../lds_t512/README.md) on `mixed_poly_ds` ($x_{t+1} = r\, U_k(W \hat{x}_t) + w_t$ on $\mathbb{R}^4$, where $W \in \mathbb{R}^{4 \times 4}$ has unit-norm rows drawn uniformly on $S^3$, $k \in \{1, 2, 3\}$ is sampled uniformly per sequence and fixed across the trajectory, $U_1(z) = 2z$, $U_2(z) = 4z^2 - 1$, $U_3(z) = 8z^3 - 4z$ are the mutually orthogonal unit-variance Chebyshev polynomials of the second kind on $S^3$, $\hat{x}_t = x_t / \|x_t\|_2$, $r \sim \mathrm{Unif}[0.96, 0.995]$, and $w_t \sim \mathcal{N}(0, (1 - r^2) I_4)$): scaled-down Transformer++ models (`L = 4`, fixed `SwiGLU = 384`, `d ∈ {64, 128, 256}` × `H ∈ {1, 2, 4}` with `d_K = d_V = d / H`, RoPE `theta = 10000`, QK RMSNorm with learned per-head scale, `transformer_truncated_reference` init) trained at `T = 512` (`30,000` updates of `32` fresh sequences, `lr = 1e-3 → 1e-5`, 5 seeds `11, 23, 37, 53, 71`), paired with matched `T = 64` and `T = 256` runs at `(d = 64, H = 1)` and `(d = 256, H = 4)` for horizon scaling (`260` runs total). [Study method and launch commands](../../../experiments/bottom_up/README.md#continuous-state-tracking-lds-and-in-context-regression) · [Run selection](selection.yaml) · [Per-run summary](summary.csv)

## Findings

All 260 runs completed cleanly with zero numerical failures. For each validation-best checkpoint, [eval_mixed_poly.py](../../../experiments/bottom_up/eval_mixed_poly.py) evaluates exact noiseless excess MSE above $r\, U_k(W \hat{x}_t)$ over the last $T / 2$ steps (overall and per degree `deg 1`, `deg 2`, `deg 3`) on 256 held-out sequences (`seed = 900601`):

- **Query-dependent polynomials win all single-head (`H = 1`) shapes at `T = 512` (3 / 3 cells):** When attention is bottlenecked to one head per layer, `query` achieves the lowest 5-seed mean held-out late MSE and excess MSE at every width — `d = 64` (`0.0599`, median `0.0580`, excess `0.0132` vs. `exp` `0.0642`, `static` `0.0658`, `softmax` `0.0789` / median `0.0632`), `d = 128` (`0.0606`, excess `0.0143` vs. `static` `0.0622`, `softmax` `0.0645`, `exp` `0.0711`), and `d = 256` (`0.0631`, excess `0.0164` vs. `static` `0.0633`, `softmax` `0.0688`, `exp` `0.1160`). The gain is largest on oscillatory `deg 3` (`0.0718` vs. `0.0811–0.1114` at `d = 64, H = 1`; `0.0747` vs. `0.0771–0.0944` at `d = 128, H = 1`). `query` also wins `d = 64, H = 4` (`0.0519`).
- **Query-dependent polynomials win every data-scarce horizon (`T = 64` and `T = 256`) at both shapes (4 / 4 cells):** At `T = 64`, `query` leads strongly at both `d = 64, H = 1` (`0.0869` excess MSE vs. `static` `0.1002`, `softmax` `0.1627`, `exp` `0.1684`) and `d = 256, H = 4` (`0.0392` vs. `static` `0.0462`, `exp` `0.0549`, `softmax` `0.0626`). At `T = 256`, `query` again wins both `(64, 1)` (`0.0255`) and `(256, 4)` (`0.0093`).
- **Multi-head (`H = 2, 4`) at long horizon (`T = 512`):** Adding heads closes the single-head gap as separate heads specialize across degrees; at `d = 256, H = 4`, all four mechanisms approach the `0.0444` noise floor (`exp` `0.0501`, excess `0.0046`; `static` `0.0508`, excess `0.0051`; `query` `0.0511`, excess `0.0053`; `softmax` `0.0514`, excess `0.0058`).
- **Optimization reliability under `H = 1`:** Across all 90 `T = 512` polynomial runs (`static` and `query`), `0 / 90` stalled in a bad basin (`max best_val_mse_late < 0.070`), whereas at `H = 1` non-polynomial baselines stalled on several seeds (`softmax d = 64, H = 1, s71` at `0.1420`; `exp d = 256, H = 1` on `3/5` seeds at `0.1188–0.1764`; slow `softmax d = 256, H = 1, s11` at `0.0879`). All `120 / 120` multi-head (`H = 2, 4`) runs converged cleanly.
- **Mechanistic check (`d = 64, H = 1, T = 512`):** Both `static` (`99.8%` linear probe accuracy by `L2` on `re67981a592b7`, `rc28371974740`) and `query` (`98.5%` / `99.2%` by `L2` on `ra83dc7be25a8`, `rc71592e282d3`) identify the sequence degree $k$ in context, but only `query` can adapt its polynomial coefficients in `L2–L3` (`L0–L1` stay static across degrees). Freezing `query`'s dynamic coefficients to 3 per-degree constant vectors preserves most of its advantage (`0.0114 → 0.0137` on `s11`; `0.0181 → 0.0193` on `s23`), while collapsing to 1 global constant knocks excess MSE up to `0.0205` (`+80%`, matching `static s11`'s `0.0212`) and `0.0253` (`+40%`).
- **Limitations:** Five seeds (`11, 23, 37, 53, 71`) per coordinate; `softmax` at `d = 64, H = 1` has one stuck seed (`s71 = 0.1420`, vs. `0.0629–0.0633` on the other 4 seeds, median `0.0632`), and `exp` at `d = 256, H = 1` stalls on `3/5` seeds (`0.1188–0.1764`).

## Figures

- [mixed_poly_ds_t512.png](mixed_poly_ds_t512.png) — `3 × 3` `(d × H)` held-out late MSE learning curves at `T = 512` (`5k..30k` updates).
- [mixed_poly_ds_horizon_scaling.png](mixed_poly_ds_horizon_scaling.png) — Excess MSE above $r\, U_k(W \hat{x}_t)$ vs. horizon `T ∈ {64, 256, 512}` at `(d = 64, H = 1)` and `(d = 256, H = 4)`.

## Regeneration

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/bottom_up/mixed_poly_ds_t512
scaffolds/transformer/.venv/bin/python -m results.bottom_up.mixed_poly_ds_t512.summarize
scaffolds/transformer/.venv/bin/python -m pytest -q results/bottom_up/mixed_poly_ds_t512/tests/test_summary_mixed_poly_ds_t512.py
```
