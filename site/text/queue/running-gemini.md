*Updated 2026-12-05 at 20:03 EST.*

Every Gemini run not yet on the site.

#### In progress

- **Monotone log-hinge** $\exp(\beta_- s + (\beta_+ - \beta_-)\,\mathrm{softplus}(s - \tau))$, learning rate ×2, $d_K = 64$
  - Static, initialized at $e^s + e^{2s}$ (in acceptance)
  - Static, initialized at $e^s$ (allocated)
  - Query, initialized at $e^s + e^{2s}$ (allocated)

#### Finished

- **Rule-switched tag-matching games** (bottom-up NTP, 2-layer, 1-head, $d = 64$)
  - Exp
  - Static, $m = 2$
  - Query, $m = 2$
