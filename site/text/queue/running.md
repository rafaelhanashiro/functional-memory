*Updated 2026-12-06 at 23:29 EST.*

Every run on Kennel since the yellow box's runs, Claude's and Codex's (Codex's are marked), without the stability reruns. The [polynomial learning dynamics results](diagnostics-learning-dynamics.html) are on the Diagnostics tab.

#### In progress

- **Query SoS on $z = e^s$ with a degree-8 core, starting at $h(z) = z^2$**, $d_K = 64$
  - $h_t(e^s)$
  - $\mathrm{softplus}(s)\,h_t(e^s)$

Codex's **fixed Taylor $e^s\,T_8(z)$**, $z = \mathrm{softplus}(s)$, learning rate ×2, $d_K = 64$, failed at start-up on 11-26 and has not been resubmitted.

#### Finished

- **Learning rate**, $d_K = 8$
  - $e^s\,h_t(z)$, total degree 8 on the row-power shifted kernel: ×1, ×2, ×4
- **Query polynomial residual on a fixed base**, starting at zero, $m = 8$, $d_K = 64$ · Codex
  - Taylor base
  - Exp base
- **Flexformer, nonstationary**, $d_K = 64$ · Codex: 64 frequencies, 128 frequencies
- **Separate negative-score branches**, $m = 8$, $d_K = 64$. Each keeps its kernel for $s \ge 0$; for $s < 0$, with $u = -s$:
  - Query polynomial $p_t$: $e^s p_t(s)$, $e^s p_t(0)$, $p_t(0)/D(u)$ with positive quartic coefficients
  - Query SoS $h$ · Codex: $e^s h(s)$, $e^s h(0)$, $h(0)/D(u)$ with positive quartic coefficients, with a quartic SoS denominator, and with unrestricted quartic coefficients (numerical failure at update 2,136)
- **Query SoS with the softplus prefactor** $z\,h_t(z)$, $d_K = 64$ · Codex
  - Core 4
  - Core 2
