*Updated 2026-12-06 at 02:45 EST.*

Every Gemini run not yet on the site.

#### In progress

- **Continuous state tracking (LDS) and in-context regression** (scaled-down Transformer++, 4 layers, $d_K = d_V = 64$, $H \in \{1, 2, 4\}$, 144 runs across 2 seeds on Kennel Ampere)
  - Tasks: LDS, switching LDS, linear ICL, quadratic ICL, spherical-RBF ICL, mixed ICL (ID + OOD length & $2\times$ scale evals)
  - Mechanisms: static ($m = 4$), query tanh ($m = 4$), unnormalized exp (`head_rms_norm`), softmax
- **Monotone log-hinge** $\exp(\beta_- s + (\beta_+ - \beta_-)\,\mathrm{softplus}(s - \tau))$, learning rate ×2, $d_K = 64$
  - Static, initialized at $e^s + e^{2s}$ (in acceptance)
  - Static, initialized at $e^s$ (allocated)
  - Query, initialized at $e^s + e^{2s}$ (allocated)

#### Finished

- **Rule-switched tag-matching games** (bottom-up NTP, 2-layer, 1-head, $d = 64$)
  - Exp
  - Static, $m = 2$
  - Query, $m = 2$
