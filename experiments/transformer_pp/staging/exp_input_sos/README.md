# Exp input to the query sum of squares

Opened 2026-12-06. Degree-eight query SoS polynomials at Q/K width 64 and the recipe's rate, with the polynomial's
input `z` the raw score `s`, its softplus, or `e^s`, each alone or times a prefactor of the raw score. The two `e^s`
rows are this topic's runs; the others are placed in
[SoS score prefactors](../../results/pretraining/parametrizations/prefactors/sos_score_prefactors/README.md). Runs
and pins: [selection.yaml](selection.yaml).

| Input `z` | `h(z)` | `softplus(s) h(z)` | `e^s h(z)` |
| --- | --- | --- | --- |
| `s` | 14.196 (−0.43%) | 14.097 (−1.12%) | 14.089 (−1.18%) |
| `softplus(s)` | 14.339 (+0.57%) | — | **14.067** (−1.33%) |
| `e^s` | 14.144 (−0.79%) | 14.203 (−0.38%) | — |

Validation-best perplexity (% vs exp, 14.257), every run at update 7,500. A softplus prefactor on `z = softplus(s)` is
the input power `z h(z)`, and an `e^s` prefactor on `z = e^s` is a polynomial in `e^s`, so neither is a cell.

- Without a prefactor, `e^s` is the best input: 14.144, below the raw score (14.196) and softplus (14.339), and 0.79%
  below exp.
- With the softplus prefactor, `e^s` is worse than the raw score: 14.203 against 14.097.
- The best SoS stays `e^s h(softplus(s))`, 14.067.

**Runs.**
- `r241d84b3b149` (`h_t(e^s)`) and `r56617bc95cc7` (`softplus(s) h_t(e^s)`) are `r41a4c74c5f58`'s and
  `r41662adb22fa`'s recipes with `z = e^s`.
- Both start at `q1 = z`, `q2 = 0.01`, so `h(z) = z^2 + 10^-4`: exponential attention at twice the score.
- `e^(8s)` overflows FP32 above `s = 11`, so both run the row-power shifted polynomial on its fused kernel.

**Limits.**
- One seed each.
- The `e^s` rows start at `e^(2s)`. The other rows start at the Taylor polynomial, close to exp attention (times
  their prefactor).

**Placing.** Add the two runs to `sos_score_prefactors` as a `z = e^s` row group: its selection and its table code.
