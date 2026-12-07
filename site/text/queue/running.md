*Updated 2026-12-06 at 19:14 EST.*

Every run on Kennel since the yellow box's runs, Claude's and Codex's (Codex's are marked), without the stability reruns. The gradient-dynamics runs are in the green box below.

#### In progress

Nothing is training on Kennel. Codex's **fixed Taylor $e^s\,T_8(z)$**, $z = \mathrm{softplus}(s)$, learning rate ×2, $d_K = 64$, failed at start-up on 11-26 and has not been resubmitted.

#### Finished

- **$e^s\,h_t(z)$ with a degree-4 core** (affine query SoS on $z = \mathrm{softplus}(s)$), $d_K = 64$, learning rate ×1: on the Learned polynomials page
- **Learning rate**, $d_K = 4$
  - $e^s\,h_t(z)$ with a degree-16 core (affine query SoS on $z = \mathrm{softplus}(s)$) · Codex: ×1, ×2, ×4
- **Learning rate**, $d_K = 8$
  - $e^s\,h_t(z)$, total degree 8 on the row-power shifted kernel: ×1, ×2, ×4
- **Query polynomial residual on a fixed base**, starting at zero, $m = 8$, $d_K = 64$ · Codex
  - Taylor base
  - Exp base
- **Pure tanh square-factor SoS core of degree 16, learning rate ×4**, $d_K = 4$
  - $z\,h_t(z)$, raw-input L2
  - $z\,h_t(z)$, plain input
  - $e^s\,h_t(z)$, raw-input L2
  - $e^s\,h_t(z)$, plain input
- **$e^s\,h_t(z)$ with a degree-8 core and raw-input L2**, $d_K = 64$: learning rate ×1, ×2 and ×4
- **Flexformer, nonstationary**, $d_K = 64$ · Codex: 64 frequencies, 128 frequencies
- **Query polynomial under a prefactor of the raw score**, $m = 8$, $d_K = 64$
  - $e^s\,p_t(s)$
  - $\mathrm{softplus}(s)\,p_t(s)$
- **Separate negative-score branches**, $m = 8$, $d_K = 64$. Each keeps its kernel for $s \ge 0$; for $s < 0$, with $u = -s$:
  - Query polynomial $p_t$: $e^s p_t(s)$, $e^s p_t(0)$, $p_t(0)/D(u)$ with positive quartic coefficients
  - Query SoS $h$ · Codex: $e^s h(s)$, $e^s h(0)$, $h(0)/D(u)$ with positive quartic coefficients, with a quartic SoS denominator, and with unrestricted quartic coefficients (numerical failure at update 2,136)
- **Unscaled cosine score** (queries and keys unit-normalized, no head scale), $d_K = 4$
  - Exp
  - Affine tanh query, $m = 8$ · Codex
  - $z\,h_t(z)$, core 8 · Codex
- **Pure tanh square factors** $F_j = f_j \tanh(\hat x\, w_j + \beta_j)$ **for $z\,h_t(z)$ with a degree-16 core**, $d_K = 4$
  - Learning rate ×2
- **Query SoS with the softplus prefactor** $z\,h_t(z)$, $d_K = 64$ · Codex
  - Core 4
  - Core 2
- **Even powers 2–8 with query sigmoid gates**, $d_K = 4$ · Codex
  - QK score, gates from 1/2
  - Cosine score, gates from 1/2
  - QK score, gates from Taylor
- **The same three plus a gated exponential**, $d_K = 4$
  - $m = 8$: all three
  - $m = 16$, even powers to 16: all three · Codex
- **Cosine score, gates from 1/2, gate learning rate by order**, $d_K = 4$
  - $2/r$
  - $r/2$
- **Static $z\,h(z)$**, $d_K = 4$ · Codex
- **Cosine score with a sigmoid gate on every power**, $d_K = 4$ · Codex
  - $m = 8$
  - $m = 16$

#### The yellow box's runs (all finished)

- **Fixed kernels**
  - Swish
- **Query**
  - Softplus + prefactor
- **Static**
  - Softplus + prefactor
  - Softplus
- **Prefactor**
  - softplus · SoS(score)
  - exp · SoS(score)
  - exp · SoS(softplus)
  - sigmoid · SoS(score)
  - sigmoid · SoS(softplus)
  - swish · SoS(score)
  - swish · SoS(softplus)
