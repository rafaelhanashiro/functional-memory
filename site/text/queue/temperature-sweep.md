### Temperature sweep

*Updated 2026-12-07 at 17:59 EST.*

Sweeping initial QK RMSNorm per-head scale (`qk_norm_head_scale_initial`, i.e., $\gamma_h(0) = \log c$ on $s' = \exp(\gamma_h)\, s$) and query-dependent temperature (`qk_norm_token_scale: cosine` and `tanh`), at $d_K = 64$, learning rate ×2 (branch `ag/temperature-sweep`). Motivated by plain `exp` jumping from 14.212 to 14.068 when initialized at `head_scale = 2.0`.

#### In progress

- **SoS temperature sweep** ($m = 8$ core, Mosaic on B200, learning rate ×2, $d_K = 64$) — *prioritized first*
  - Query $e^s\,h_t(\mathrm{sp}(s))$: initial `head_scale` 1.5 (`r9e7aaab7ea25`), 2.0 (`r8a8bcbf9b0bf`) *(baseline @ 1.0: 14.001)*
  - Query $\mathrm{sp}(s)\,h_t(\mathrm{sp}(s))$: initial `head_scale` 2.0 (`r9862822c2e13`) *(baseline @ 1.0: 14.168)*
  - Static $e^s\,h(\mathrm{sp}(s))$: initial `head_scale` 1.5 (`rd9519424237f`) *(baseline @ 1.0: 14.053)*
  - Query $h_t(\mathrm{sp}(s))$, no prefactor: initial `head_scale` 2.0 (`r6de407844e3a`)
  - Static $h(\mathrm{sp}(s))$, no prefactor: initial `head_scale` 2.0 (`r95e8d1e6374f`; branch `ag/static-sos-sp-hs2`)
  - Query $\mathrm{sp}(s)\,h_t(s)$, raw scores + softplus prefactor: initial `head_scale` 2.0 (`rad6cb202a983`) *(baseline @ 1.0: 14.166)*
  - Query $e^s\,h_t(s)$, raw scores + exp prefactor: initial `head_scale` 1.5 (`r665f01cb4b89`) *(baseline @ 1.0: 14.063)*
- **Exp temperature sweep and query-dependent temperature** (`fused`, learning rate ×2, $d_K = 64$)
  - Exp with initial `head_scale`: 3.0 (`r311e26680a92`), 4.0 (`r31326de52dca`)
  - Exp + query-dependent temperature (`qk_norm_token_scale: cosine`, `W` decay) at initial `head_scale = 2.0` (`rf9b0c45bdc99`)
  - Exp + query-dependent temperature (`qk_norm_token_scale: tanh`, `W` decay) at initial `head_scale = 2.0` (`r9c999660e1c1`; branch `ag/exp-tanh-tokscale`)
- **Query-dependent temperature on ORCD** (`qk_norm_token_scale: cosine`, `W` decay; $m = 8$, Mosaic on H200, $d_K = 64$; branch `claude/query-temperature-dk64`) — queued, the four SoS runs first
  - Static $e^s\,h(\mathrm{sp}(s))$, learning rate ×2, initial `head_scale` 1.0 (`r414a5cec9cef`) *(baseline: 14.053)*
  - Query $e^s\,h_t(\mathrm{sp}(s))$, learning rate ×2, initial `head_scale` 1.0 (`r863e2d890568`) *(baseline: 14.001)*
  - Static $h(\mathrm{sp}(s))$, no prefactor, learning rate ×2, initial `head_scale` 2.0 (`r22f47442a482`) *(baseline: `r95e8d1e6374f`)*
  - Query $h_t(\mathrm{sp}(s))$, no prefactor, learning rate ×2, initial `head_scale` 2.0 (`r429be5b94855`) *(baseline: `r6de407844e3a`)*
  - Static direct polynomial, learning rate ×1, initial `head_scale` 1.0 (`r79751bcd40fb`) *(baseline: 14.294)*
  - Query direct polynomial, learning rate ×1, initial `head_scale` 1.0 (`rf9362e573e4f`) *(baseline: 14.323)*

#### Finished anchors

- Exp with initial `head_scale = 2.0` (`r3359e56ed601`, 14.068 vs. 14.212 at 1.0; branch `ag/exp-head-scale-init2`)
- Fixed log-hinge `(1, 2, 0)`, $e^s + e^{2s}$ (`rec5998f885b5`, 14.072; branch `ag/static-poly-diagnostics`)

#### Planned / future (not yet queued)

- **Higher `exp` temperature:** initial `head_scale = 6.0` (if `3.0` and `4.0` keep improving)
- **Regular raw polynomials** *(deferred for another cluster)*: temperature sweep on direct static and query polynomials ($m = 8$ or $12$) and raw-$s$ SoS without prefactor ($m = 12$) at moderate initial `head_scale` ($\approx 1.25\text{--}1.5$, checking negative-tail stability)
- **Static softplus-prefactor SoS:** static $\mathrm{sp}(s)\,h(\mathrm{sp}(s))$ at initial `head_scale = 2.0`
- **Query-dependent temperature** (`qk_norm_token_scale: cosine`, plus an unconstrained linear query-temperature readout) applied to *(the cosine readout on both polynomials and four SoS kernels is queued on ORCD, above)*:
  - Static polynomial
  - Query polynomial
  - Winning SoS model from the sweep above
- **Base learning rate (×1) and normalized softmax checks:** `exp` (×1) and normalized softmax (×1 and ×2) at initial `head_scale = 2.0` (and the `exp` optimum)
- **Exp-input SoS ($z = e^s$) temperature sweep:** $h_t(e^s)$ and $\mathrm{sp}(s)\,h_t(e^s)$ across initial `head_scale` (their $q_1 = z$ start already places them at effective slope 2 at `head_scale = 1.0`)
