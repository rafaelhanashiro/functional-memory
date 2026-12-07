*Updated 2026-12-07 at 17:59 EST.*

Every run on ORCD not yet on the site.

#### In progress

- **Plain scaled dot-product attention, follow-ups**, $d_K = 64$
  - $e^s\,h_t(z)$ (exp prefactor), core 8, no QK norm, on the overflow-safe row-power shifted kernel, $\times 1$:
    training (update 5,780 of 7,570)
- **Query-dependent temperature** (`qk_norm_token_scale: cosine`, `W` decay), $d_K = 64$, $m = 8$, Mosaic on H200
  - Static $e^s\,h(\mathrm{sp}(s))$, $\times 2$: queued
  - Query $e^s\,h_t(\mathrm{sp}(s))$, $\times 2$: queued
  - Static $h(\mathrm{sp}(s))$, no prefactor, initial head scale 2, $\times 2$: queued
  - Query $h_t(\mathrm{sp}(s))$, no prefactor, initial head scale 2, $\times 2$: queued
  - Static direct polynomial, $\times 1$: queued behind the four above
  - Query direct polynomial, $\times 1$: queued behind the four above

#### Finished

- **Plain scaled dot-product attention, follow-ups**, $d_K = 64$
  - $e^s\,h_t(z)$ (exp prefactor), core 8, no QK norm, on the row-power shifted kernel, $\times 2$: numerical
    failure at update 1,761 (gradient overflow)
  - Static, $m = 8$, with QK norm, at $\times 2$ the learning rate
