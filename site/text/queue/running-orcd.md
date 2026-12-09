*Updated 2026-12-08 at 23:20 EST.*

Every run on ORCD not yet on the site.

#### In progress

- **Query-dependent temperature** (`qk_norm_token_scale: cosine`, `W` decay), $d_K = 64$, $m = 8$, Mosaic on H100
  - Static $h(\mathrm{sp}(s))$, no prefactor, initial head scale 2, $\times 2$: queued to resume from its checkpoint at
    1,500 of 7,570 (preempted at update 1,551)

#### Finished

- **Plain scaled dot-product attention, follow-ups**, $d_K = 64$
  - $e^s\,h_t(z)$ (exp prefactor), core 8, no QK norm, on the row-power shifted kernel, $\times 1$
  - $e^s\,h_t(z)$ (exp prefactor), core 8, no QK norm, on the row-power shifted kernel, $\times 2$: numerical
    failure at update 1,761 (its gradient's norm overflowed FP32)
  - Static, $m = 8$, with QK norm, at $\times 2$ the learning rate
- **Query-dependent temperature** (`qk_norm_token_scale: cosine`, `W` decay), $d_K = 64$, $m = 8$, Mosaic on H100
  - Static $e^s\,h(\mathrm{sp}(s))$, $\times 2$: numerical failure at update 3,962 (NaN in the forward pass)
  - Query $e^s\,h_t(\mathrm{sp}(s))$, $\times 2$
  - Query $h_t(\mathrm{sp}(s))$, no prefactor, initial head scale 2, $\times 2$
  - Static direct polynomial, $\times 1$
  - Query direct polynomial, $\times 1$
