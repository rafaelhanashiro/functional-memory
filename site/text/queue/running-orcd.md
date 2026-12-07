*Updated 2026-12-07 at 15:37 EST.*

Every run on ORCD not yet on the site.

#### In progress

- **Plain scaled dot-product attention, follow-ups**, $d_K = 64$
  - $e^s\,h_t(z)$ (exp prefactor), core 8, no QK norm, on the overflow-safe row-power shifted kernel, $\times 1$:
    training (update 5,500 of 7,570)

#### Finished

- **Plain scaled dot-product attention, follow-ups**, $d_K = 64$
  - $e^s\,h_t(z)$ (exp prefactor), core 8, no QK norm, on the row-power shifted kernel, $\times 2$: numerical
    failure at update 1,761 (gradient overflow)
  - Static, $m = 8$, with QK norm, at $\times 2$ the learning rate
