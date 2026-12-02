*Updated 2026-12-02 at 11:53 EST.*

Every run on Kennel since the yellow box's runs, Claude's and Codex's (Codex's are marked), without the stability reruns. The gradient-dynamics runs are in the green box below.

#### In progress

Nothing is training on Kennel. Codex's **fixed Taylor $e^s\,T_8(z)$**, $z = \mathrm{softplus}(s)$, learning rate ×2, $d_K = 64$, failed at start-up on 11-26 and has not been resubmitted.

#### Bottom-up experiments · Codex

Three comparisons finished on Kennel on November 30. [Bottom-up results](https://github.com/rafaelhanashiro/functional-memory/tree/main/results/bottom_up)

- **Single head with fixed scores (12 runs).** Given scores 0, 1 and 2, can one head learn how much weight to give each score from sampled colors? Both heads learned the 1, 3, 9 rule. For the 1, 9, 9 rule, the degree-four polynomial learned average relative weights of **1, 9.05, 8.95** across three seeds. The exponential learned **1, 1.97, 3.89**.
- **Tag matching in a language model (4 runs).** Each model had to learn which tags matched the query as well as how to weight them. Exp with per-head RMSNorm had lower overall error on both rules. On the rule where each match triples the weight, switching the query from A to B barely changed the models’ preference between the two single-tag colors on average. [Tag-matching results](https://github.com/rafaelhanashiro/functional-memory/tree/main/results/bottom_up/tag_evidence)
- **Token-pair lookup (4 runs).** Does reversing a query pair reverse the attention scores used to retrieve its value? All four models guessed the same value on every held-out lookup (12.35% accuracy), leaving the question open. [Pair-lookup results](https://github.com/rafaelhanashiro/functional-memory/tree/main/results/bottom_up/pair_lookup)

#### Finished

- **Static $e^s\,h(z)$** (static SoS on $z = \mathrm{softplus}(s)$), $d_K = 64$
  - Degree-8 core: learning rate ×1 and ×2
  - Degree-12 core: learning rate ×1 and ×2
- **Learning rate**, $d_K = 4$
  - Exp: ×½, ×2, ×3, ×4, ×5, ×6
  - $z\,h_t(z)$ with a degree-16 core: ×½, ×2, ×3, ×4, ×5, ×6, ×8
  - $z\,h_t(z)$ with a degree-8 core: ×2, ×4, ×8
  - $\mathrm{softplus}(s)\,h_t(s)$, SoS core 8 on the raw score: ×1, ×2, ×4
  - $e^s\,h_t(z)$ with a degree-16 core (affine query SoS on $z = \mathrm{softplus}(s)$) · Codex: ×1, ×2, ×4
- **Learning rate**, $d_K = 8$
  - Exp: ×2, ×4, ×6
  - Query, $m = 8$: ×2, ×4
  - $z\,h_t(z)$ with a degree-8 core: ×2, ×4, ×6
  - $z\,h_t(z)$ with a degree-16 core: ×4, ×6
  - $e^s\,h_t(z)$, total degree 8 on the row-power shifted kernel: ×1, ×2, ×4
- **Query polynomial residual on a fixed base**, starting at zero, $m = 8$, $d_K = 64$ · Codex
  - Taylor base
  - Exp base
- **Twice the Chinchilla budget**, $d_K = 4$ (15,140 updates)
  - Exp
  - Exp, learning rate ×2
  - $z\,h_t(z)$ with a degree-16 core, learning rate ×2
  - $z\,h_t(z)$ with a degree-16 core, learning rate ×4
- **Pure tanh square-factor SoS core of degree 16, learning rate ×4**, $d_K = 4$
  - $z\,h_t(z)$, raw-input L2
  - $z\,h_t(z)$, plain input
  - $e^s\,h_t(z)$, raw-input L2
  - $e^s\,h_t(z)$, plain input
- **$e^s\,h_t(z)$ with a degree-12 core** ($z = \mathrm{softplus}(s)$), $d_K = 64$: learning rate ×1 and ×2
- **$e^s\,h_t(z)$ with a degree-8 core and raw-input L2**, $d_K = 64$: learning rate ×1, ×2 and ×4
- **Flexformer, nonstationary**, $d_K = 64$ · Codex: 64 frequencies, 128 frequencies
- **Exponential prefactors**, $d_K = 4$
  - $\mathrm{softplus}(s)\,e^s$
  - $\mathrm{sigmoid}(s)\,e^s$
- **Learning rate**, $d_K = 64$
  - Exp ×½
  - $z\,h_t(z)$ with a degree-8 core ×½
  - $f(s)\,h_t(s)$, query SoS core 8 on the raw score (ORCD runs the softplus-input counterparts):
    - exp prefactor ×2 and ×4
    - softplus prefactor ×2 and ×4
    - sigmoid prefactor ×2 and ×4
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
  - Learning rate as the partner's
  - Learning rate ×2
- **Degree 16 on the shifted kernel**, $d_K = 4$
  - Query
  - Fixed Taylor (restarted after an over-strict validation check stopped it at update 5,500)
- **Pure tanh query coefficients** $c_r = \tanh(\hat x\, w_r + \beta_r)/r!$, $d_K = 4$
  - $P_t(s)$, $m = 8$
  - $P_t(s)$, $m = 16$
  - $\mathrm{softplus}(s)\,P_t(s)$, $m = 8$
  - $\mathrm{softplus}(s)\,P_t(s)$, $m = 16$
  - $e^s P_t(s)$, $m = 8$
  - $e^s P_t(s)$, $m = 16$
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
- **Parts of $z\,h_t(z)$**, $d_K = 4$
  - $h_t(s)$
  - $h_t(z)$
  - $z\,h_t(z)$ with a degree-16 core
- **Static $z\,h(z)$**, $d_K = 4$ · Codex
- **Cosine score with a sigmoid gate on every power**, $d_K = 4$ · Codex
  - $m = 8$
  - $m = 16$

#### The yellow box's runs (all finished)

- **Fixed kernels**
  - Swish
- **Scaling $d_K = 4, 8, 16$**, each at all three widths
  - Query
  - Static
  - Taylor
  - SoS + prefactor
  - Exp
  - Softmax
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
