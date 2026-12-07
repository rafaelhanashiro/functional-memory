# Do learned polynomials beat exp and softmax on continuous state tracking and in-context regression?

Opened 2026-12-06. All 144 runs use scaled-down Transformer++ blocks (`L = 4`, `d_K = d_V = 64`, `H ∈ {1, 2, 4}` with `d ∈ {64, 128, 256}` and SwiGLU `{192, 384, 640}`, RoPE `theta = 10000`, QK RMSNorm with learned per-head scale, `transformer_truncated_reference` init) with linear continuous input/output projections and MSE loss across 15,000 updates of 64 fresh sequences (`T = 64`). [Study method and launch commands](../../../experiments/bottom_up/README.md#continuous-state-tracking-lds-and-in-context-regression) · [Run selection](selection.yaml) · [Per-run summary](summary.csv)

## Findings

Mean best held-out late MSE across seeds 11 and 23 (zero-predictor baseline = `1.000` on every task; lower is better).

| Task | Heads | Static poly (`m=4`) | Query poly (`m=4`) | Exp (unnorm) | Softmax |
| --- | :---: | ---: | ---: | ---: | ---: |
| `lds` (Bayes `0.0444`) | `H=1` | 0.0625 | **0.0558** | 0.0608 | 0.0607 |
| | `H=2` | **0.0513** | 0.0516 | 0.0523 | 0.0530 |
| | `H=4` | **0.0503** | 0.0504 | **0.0503** | 0.0507 |
| `switching_lds` | `H=1` | **0.3875** | 0.3876 | 0.4336 | 0.3915 |
| | `H=2` | 0.3547 | **0.3423** | 0.3731 | 0.3747 |
| | `H=4` | 0.3126 | 0.3211 | 0.3169 | **0.3066** |
| `icl_linear` (Bayes `0.0025`) | `H=1` | 0.0052 | **0.0051** | 0.0099 | 0.0101 |
| | `H=2` | 0.0051 | **0.0049** | 0.0062 | 0.0053 |
| | `H=4` | **0.0048** | **0.0048** | 0.0052 | **0.0048** |
| `icl_quadratic` | `H=1` | 0.4313 | **0.4291** | 0.6662 | 0.4841 |
| | `H=2` | 0.5299 | 0.6367 | 0.5721 | **0.4386** |
| | `H=4` | 0.4561 | 0.4577 | 0.4632 | **0.3281** |
| `icl_rbf` | `H=1` | **0.2708** | 0.2711 | 0.2983 | 0.3252 |
| | `H=2` | 0.2604 | **0.2579** | 0.2874 | 0.2659 |
| | `H=4` | 0.2520 | **0.2493** | 0.2795 | 0.2519 |
| `icl_mixed` | `H=1` | 0.2388 | **0.2364** | 0.2737 | 0.2819 |
| | `H=2` | 0.2247 | **0.2163** | 0.2529 | 0.2249 |
| | `H=4` | 0.2065 | **0.1953** | 0.2407 | 0.2077 |

- Across all 36 `task × H × seed` settings, polynomial attention beats unnormalized `exp` in `32/36` ID and `30/36` OOD `2×`-scale comparisons, and beats `softmax` in `26/36` ID and `25/36` OOD `2×`-scale comparisons.
- At `H = 1`, `query` beats both `exp` and `softmax` on all six tasks (cutting `icl_linear` MSE in half ID and by ~3× on OOD `2×` scale while converging from Taylor to signed linear `p(s) ≈ s`).
- On `icl_mixed`, `query` achieves the lowest mean MSE at every head count (`H = 1, 2, 4`) and adapts its effective polynomial coefficients per prompt subtask.
- **Limitations:** Two seeds (`11`, `23`) per coordinate; `softmax` catches up on single-regime tasks at `H = 4`, extrapolates more reliably to `T = 128` on `lds` and `switching_lds`, and outperforms unnormalized models on standalone `icl_quadratic` at `H = 2, 4`.

## Regeneration

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh results/bottom_up/continuous_icl_lds
scaffolds/transformer/.venv/bin/python -m results.bottom_up.continuous_icl_lds.summarize
scaffolds/transformer/.venv/bin/python -m pytest -q results/bottom_up/continuous_icl_lds/tests/test_summary.py
```
