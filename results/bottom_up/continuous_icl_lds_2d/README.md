# How do width `d`, head count `H`, and 4× data separate attention mechanisms on continuous state tracking and in-context regression?

Opened 2026-12-07. All 432 runs decouple width `d` from head count `H` in scaled-down Transformer++ blocks (`L = 4`, fixed `SwiGLU = 384`, `d ∈ {64, 128, 256}` × `H ∈ {1, 2, 4}` with `d_K = d_V = d / H`, RoPE `theta = 10000`, QK RMSNorm with learned per-head scale, `transformer_truncated_reference` init) with linear continuous input/output projections and MSE loss across 60,000 AdamW updates of 64 fresh sequences (3.84M sequences/run, 4× the [15k diagonal sweep](../continuous_icl_lds/README.md)) and a 10× lower LR floor (`lr = 1e-3 → 1e-5`, `warmup = 300`, `wd = 0.01`, `T = 64`). [Study method and launch commands](../../../experiments/bottom_up/README.md#continuous-state-tracking-lds-and-in-context-regression) · [Run selection](selection.yaml) · [Per-run summary](summary.csv)

## Findings

All 432 runs completed cleanly with zero numerical failures (`421/432` reached their validation best at step `60,000`; `432/432` at `≥ 54,000`; `max |best − terminal| = 9.0e-5`). Across all `108` `(task, d, H, seed)` coordinates, learned degree-4 polynomials beat unnormalized `exp` in `98/108` ID (`77/108` OOD `2×` scale) and beat `softmax` in `87/108` ID (`66/108` OOD `2×` scale). Across the `54` 2D `(task, d, H)` cell means (2 seeds each), polynomials win `44/54` cells (`query` 28, `static` 16), `softmax` wins `9/54`, and `exp` wins `1/54`:

- **`lds` (poly 9/9: `static` 6, `query` 3):** Head count `H` is the main bottleneck rather than width `d`. At `H = 1`, `exp` and `softmax` stay near `0.056–0.057` across all widths, whereas moving `H = 1 → 2` at fixed `d = 64` (matched parameter count) drops every mechanism to `0.0505–0.0525`. At `H = 1`, `query` partially compensates (`0.0539` at `d = 64`, `0.0511` at `d = 256`).
- **`switching_lds` (poly 8/9: `query` 6, `static` 2; `exp` 1):** 4× data + lower LR floor cuts MSE nearly in half relative to 15k steps (`0.37–0.44 → 0.210`). `H = 1` hits a hard `~0.37` ceiling at every width and `d = 64` hits a `~0.31` ceiling at `H = 2, 4`; breaking below `0.26` requires both larger `d` and `H ≥ 2` (`query` leads `d = 128, H = 4` at `0.253` and `d = 256, H = 2` at `0.270`; unnormalized `exp` leads `d = 256, H = 4` at `0.210` vs `query` `0.236`, `static` `0.261`, `softmax` `0.278`).
- **`icl_linear` (poly 9/9: `query` 8, `static` 1):** At `H = 1` across every width `d ∈ {64, 128, 256}`, both polynomials reach `0.0045–0.0046` (near the `0.0025` noise floor), while `softmax` stalls at `0.0062–0.0071` and `exp` worsens with width (`0.0077 → 0.0112`, up to `2.5×` worse); `H ≥ 2` lets `exp` and `softmax` catch up to `~0.0043`.
- **`icl_quadratic` (`softmax` 8/9, `static` 1/9):** With 4× data, normalized `softmax` breaks below the `~0.44` plateau in `8/9` cells (reaching `0.206` at `d = 128, H = 4` and `0.287` at `d = 256, H = 2`), while all three unnormalized (`head_rms_norm`) mechanisms remain stalled around `0.37–0.46` (and up to `0.66–0.74` at `H = 1`).
- **`icl_rbf` (poly 8/9: `static` 5, `query` 3; `softmax` 1):** Polynomials lead both `exp` and `softmax` in `8/9` cells (`0.233` at `d = 128, H = 4` and `d = 256, H = 4`). Increasing `H` helps monotonically, whereas increasing `d` alone at `H = 1` slightly degrades every mechanism.
- **`icl_mixed` (poly 9/9: `query` 8, `static` 1):** `query` beats `static`, `softmax`, and `exp` in `8/9` cells (overall best `0.1583` at `d = 256, H = 4` vs `softmax` `0.1617`, `static` `0.1681`, `exp` `0.1916`; and `0.1614` vs `0.1689` / `0.1776` / `0.1959` at `d = 128, H = 4`). Notably, training on the mixed curriculum breaks the standalone `icl_quadratic` saddle: inside `icl_mixed`, `query` drives the quadratic subtask down to `0.2109` (`d = 256, H = 4`), beating `softmax` (`0.2229`) and `static` (`0.2366`). At `d = 64`, `H = 4` (`d_K = 16`) underperforms `H = 2` (`d_K = 32`), showing the `H` vs `d_K` trade-off.
- **Limitations:** Two seeds (`11`, `23`) per cell; `switching_lds` shows noticeable seed variance around its phase transition at `(d = 256, H = 2)` and `(d = 256, H = 4)`; standalone `icl_quadratic` remains harder to optimize for unnormalized mechanisms than for `softmax`.

## Figures

Per-task `3 × 3` `(d × H)` learning-curve grids over 60,000 updates (`rows = d ∈ {64, 128, 256}`, `cols = H ∈ {1, 2, 4}`, individual seeds faint, 2-seed mean bold):

- [lds.png](lds.png) · [switching_lds.png](switching_lds.png)
- [icl_linear.png](icl_linear.png) · [icl_quadratic.png](icl_quadratic.png) · [icl_rbf.png](icl_rbf.png) · [icl_mixed.png](icl_mixed.png)

## Regeneration

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/bottom_up/continuous_icl_lds_2d
scaffolds/transformer/.venv/bin/python -m results.bottom_up.continuous_icl_lds_2d.summarize
scaffolds/transformer/.venv/bin/python -m pytest -q results/bottom_up/continuous_icl_lds_2d/tests/test_summary_2d.py
```
