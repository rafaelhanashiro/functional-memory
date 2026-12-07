*Updated 2026-12-07 at 11:33 EST.*

Every run on Kennel since the yellow box's runs, Claude's and Codex's (Codex's are marked), without the stability reruns. The [polynomial learning dynamics results](diagnostics-learning-dynamics.html) are on the Diagnostics tab.

#### In progress

Nothing is training on Kennel. Codex's **fixed Taylor $e^s\,T_8(z)$**, $z = \mathrm{softplus}(s)$, learning rate ×2, $d_K = 64$, failed at start-up on 11-26 and has not been resubmitted.

#### Finished

- **Query SoS on $z = e^s$ with a degree-8 core, starting at $h(z) = z^2 + 10^{-4}$**, $d_K = 64$
  - $h_t(e^s)$
  - $\mathrm{softplus}(s)\,h_t(e^s)$
- **Learning rate**, $d_K = 8$
  - $e^s\,h_t(z)$, total degree 8 on the row-power shifted kernel: ×1, ×2, ×4
- **Query polynomial residual on a fixed base**, starting at zero, $m = 8$, $d_K = 64$ · Codex
  - Taylor base
  - Exp base
- **Flexformer, nonstationary**, $d_K = 64$ · Codex: 64 frequencies, 128 frequencies
- **Query SoS with the softplus prefactor** $z\,h_t(z)$, $d_K = 64$ · Codex
  - Core 4
  - Core 2
