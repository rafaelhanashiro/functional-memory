*Updated 2026-12-07 at 15:05 EST.*

Every Gemini run not yet on the site.

#### In progress

- Active temperature-sweep runs (7 SoS poly + 3 `exp` on Kennel, branch `ag/temperature-sweep`) are tracked in the **Temperature sweep** box below.
- **2D $(d \times H)$ 4×-data continuous state tracking (LDS) and in-context regression** (scaled-down Transformer++, 4 layers, fixed SwiGLU $= 384$, $d \in \{64, 128, 256\} \times H \in \{1, 2, 4\}$ with $d_K = d_V = d / H$, 60,000 steps / 3.84M sequences, $\mathrm{lr}\ 10^{-3} \to 10^{-5}$, 432 runs across 6 tasks × 4 mechanisms × 2 seeds on Kennel Ampere, branch `ag/continuous-icl-lds-2d`)

#### Finished

- **Static positive bases and sharpness/asymmetry controls**, learning rate ×2, $d_K = 64$ (6/6 complete on Kennel; branches `ag/exp-head-scale-init2` and `ag/static-poly-diagnostics`)
  - Exp with initial `head_scale = 2.0` (`r3359e56ed601`, 14.068)
  - Fixed log-hinge `(1, 2, 0)`, $e^s + e^{2s}$ (`rec5998f885b5`, 14.072)
  - Static $e^s \sum_{r=0}^{8} \theta_r\, z^r / r!$, $\theta = \mathrm{softmax}(\alpha)$, $z = \mathrm{softplus}(s)$ (`r508b60fde072`, 14.057)
  - Raw-$s$ unit-L2 orthonormal Hermite SoS, $m = 12$ (`rd147957f4e13`, 14.246)
  - Shifted-cosine positive Bernstein, $m = 8$, $u = (1 + \cos)/2 \in [0, 1]$ (`r62144ea77958`, 16.365)
  - Matched unit-cosine exp control, `rms_norm_cosine` (`r79542086b6c3`, 26.803)
- **Monotone log-hinge** $\exp(\beta_- s + (\beta_+ - \beta_-)\,\mathrm{softplus}(s - \tau))$, $d_K = 64$, learning rate ×2 and ×1 (6/6 complete on Kennel, branch `ag/log-hinge-dk64`)
  - Static, initialized at $e^s + e^{2s}$: ×2 (`ra6e81acc47d9`, 14.057), ×1 (`raa20d58e1545`, 14.141)
  - Query, initialized at $e^s + e^{2s}$: ×2 (`rd2503a86eb85`, 14.038), ×1 (`r55dd9865a69c`, 14.094)
  - Static, initialized at $e^s$: ×2 (`r9838d9e6dcbc`, 14.366), ×1 (`r727e11e54a4d`, 14.215)
- **Rule-switched tag-matching games** (bottom-up NTP, 2-layer, 1-head, $d = 64$)
  - Exp
  - Static, $m = 2$
  - Query, $m = 2$
