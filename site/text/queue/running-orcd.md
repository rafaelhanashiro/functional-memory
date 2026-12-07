*Updated 2026-12-06 at 23:20 EST.*

Every run on ORCD not yet on the site.

#### In progress

Nothing is training on ORCD.

#### Finished

- **Plain scaled dot-product attention** (no QK norm, no learned score scale), $d_K = 64$, at $\times 1$ and $\times 2$
  the learning rate
  - Exp: $\times 1$, $\times 2$
  - Static, $m = 8$: $\times 1$, $\times 2$
  - Query, $m = 8$: $\times 1$, $\times 2$
  - $e^s\,h_t(z)$ (exp prefactor), core 8: numerical failures (FP32 overflow) at update 273 ($\times 1$) and 265 ($\times 2$)
