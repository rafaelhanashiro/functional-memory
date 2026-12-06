*Updated 2026-12-06 at 14:09 EST.*

Every run on ORCD not yet on the site.

#### In progress

- **Plain scaled dot-product attention** (no QK norm, no learned score scale), $d_K = 64$, at $\times 1$ and $\times 2$
  the learning rate
  - Exp: $\times 1$ requeued after preemption, $\times 2$ finished
  - Static, $m = 8$: $\times 1$ and $\times 2$ finished
  - Query, $m = 8$: $\times 1$ finished, $\times 2$ training
  - $e^s\,h_t(z)$ (exp prefactor), core 8: $\times 1$ numerical failure at update 273 (FP32 overflow), $\times 2$ queued

#### Finished

- **Forks of the trained exp run at its terminal update**, $d_K = 64$, from exp $\times 2$ at update 7,570 (rebuilt by
  replaying its last 70 updates); both got the same next 7,570 batches with a fresh AdamW and the parent's schedule
  - Exp $\to$ exp
  - Exp $\to$ query, $m = 8$, Taylor-initialized
- **Learning rate at two and four times the schedule**, $d_K = 64$
  - Query, $m = 8$: $\times 2$, $\times 4$
  - Exp: $\times 2$, $\times 4$
  - $z\,h_t(z)$ (softplus prefactor), core 8: $\times 2$, $\times 4$
  - $\mathrm{softplus}(s)\,e^s$: $\times 2$, $\times 4$
  - $e^s\,h_t(z)$ (exp prefactor), core 8: $\times 2$, $\times 4$
  - $\sigma(s)\,h_t(z)$ (sigmoid prefactor), core 8: $\times 2$, $\times 4$
- **Pure tanh query coefficients** $c_r = \tanh(\hat x\, w_r + \beta_r)/r!$, $d_K = 64$
  - $P_t(s)$, $m = 8$
  - $P_t(s)$, $m = 16$
- **Tanh query** $c_r = b_r + a_r \tanh(w_r^\top x)$, their affine counterpart, $d_K = 64$
  - $p_t(s)$, $m = 16$
