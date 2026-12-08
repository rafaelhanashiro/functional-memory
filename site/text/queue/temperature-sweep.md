### Temperature sweep

*Updated 2026-12-08 at 11:55 EST.*

Sweeping initial QK RMSNorm per-head scale (`qk_norm_head_scale_initial`, i.e., $\gamma_h(0) = \log c$ on $s' = \exp(\gamma_h)\, s$) and query-dependent temperature (`qk_norm_token_scale: cosine` and `tanh`), at $d_K = 64$, learning rate ×2 (branch `ag/temperature-sweep`). Motivated by plain `exp` jumping from 14.212 to 14.068 when initialized at `head_scale = 2.0`.

#### In progress

- **Query-dependent temperature on ORCD** (`qk_norm_token_scale: cosine`, `W` decay; $m = 8$, Mosaic on H100, $d_K = 64$; branch `claude/query-temperature-dk64`)
  - Static $h(\mathrm{sp}(s))$, no prefactor, learning rate ×2, initial `head_scale` 2.0 (`r22f47442a482`) *(baseline `r95e8d1e6374f`: 14.126)*: queued to resume from its checkpoint at 500 (preempted at update 599)
  - Query $h_t(\mathrm{sp}(s))$, no prefactor, learning rate ×2, initial `head_scale` 2.0 (`r429be5b94855`) *(baseline `r6de407844e3a`: 14.087)*: queued to resume from its checkpoint at 7,000 (preempted at update 7,500 of 7,570)

#### Finished

- **Exp temperature sweep and query-dependent temperature** (`fused`, learning rate ×2, $d_K = 64$; Kennel)
  - Exp with initial `head_scale`: 2.0 (`r3359e56ed601`, **14.068** vs. 14.212 at 1.0; branch `ag/exp-head-scale-init2`), 3.0 (`r311e26680a92`, 14.151), 4.0 (`r31326de52dca`, 14.234)
  - Exp + query-dependent temperature at initial `head_scale = 2.0`: `cosine` (`rf9b0c45bdc99`, 14.077), `tanh` (`r9c999660e1c1`, 14.073; branch `ag/exp-tanh-tokscale`)
  - Fixed log-hinge `(1, 2, 0)`, $e^s + e^{2s}$ (`rec5998f885b5`, 14.072; branch `ag/static-poly-diagnostics`)
- **SoS temperature sweep** ($m = 8$ core, Mosaic on B200, learning rate ×2, $d_K = 64$; Kennel, branch `ag/temperature-sweep`)
  - Query $h_t(\mathrm{sp}(s))$, no prefactor: initial `head_scale` 2.0 (`r6de407844e3a`, **14.087**)
  - Static $h(\mathrm{sp}(s))$, no prefactor: initial `head_scale` 2.0 (`r95e8d1e6374f`, 14.126; branch `ag/static-sos-sp-hs2`)
  - Static $e^s\,h(\mathrm{sp}(s))$: initial `head_scale` 1.5 (`rd9519424237f`, 14.112) *(baseline @ 1.0: 14.053)*
  - Query $e^s\,h_t(\mathrm{sp}(s))$: initial `head_scale` 1.5 (`r9e7aaab7ea25`, 14.126), 2.0 (`r8a8bcbf9b0bf`, 14.175) *(baseline @ 1.0: 14.001)*
  - Query $\mathrm{sp}(s)\,h_t(\mathrm{sp}(s))$: initial `head_scale` 2.0 (`r9862822c2e13`, 14.160) *(baseline @ 1.0: 14.168)*
  - Query $e^s\,h_t(s)$, raw scores + exp prefactor: initial `head_scale` 1.5 (`r665f01cb4b89`, 14.167) *(baseline @ 1.0: 14.063)*
  - Query $\mathrm{sp}(s)\,h_t(s)$, raw scores + softplus prefactor: initial `head_scale` 2.0 (`rad6cb202a983`, 14.171) *(baseline @ 1.0: 14.166)*
- **Query-dependent temperature on ORCD** (`qk_norm_token_scale: cosine`, `W` decay; $m = 8$, Mosaic on H100, $d_K = 64$; branch `claude/query-temperature-dk64`)
  - Static $e^s\,h(\mathrm{sp}(s))$, learning rate ×2, initial `head_scale` 1.0 (`r414a5cec9cef`): numerical failure at update 3,962 (NaN in the forward pass) *(baseline: 14.053)*
  - Query $e^s\,h_t(\mathrm{sp}(s))$, learning rate ×2, initial `head_scale` 1.0 (`r863e2d890568`, 14.021) *(baseline: 14.001)*
  - Static direct polynomial, learning rate ×1, initial `head_scale` 1.0 (`r79751bcd40fb`, 14.311) *(baseline: 14.294)*
  - Query direct polynomial, learning rate ×1, initial `head_scale` 1.0 (`rf9362e573e4f`, 14.273) *(baseline: 14.323)*

#### Planned / future (not yet queued)

- **Higher `exp` temperature:** initial `head_scale = 6.0` *(not needed: `3.0` and `4.0` already degraded monotonically to 14.151 and 14.234)*
- **Regular raw polynomials** *(deferred for another cluster)*: temperature sweep on direct static and query polynomials ($m = 8$ or $12$) and raw-$s$ SoS without prefactor ($m = 12$) at moderate initial `head_scale` ($\approx 1.25\text{--}1.5$, checking negative-tail stability)
- **Static softplus-prefactor SoS:** static $\mathrm{sp}(s)\,h(\mathrm{sp}(s))$ at initial `head_scale = 2.0`
- **Query-dependent temperature** (`tanh` / unconstrained linear readout on poly & SoS; `cosine` on both polynomials and four SoS kernels is queued on ORCD above)
- **Base learning rate (×1) and normalized softmax checks:** `exp` (×1) and normalized softmax (×1 and ×2) at initial `head_scale = 2.0`
- **Exp-input SoS ($z = e^s$) temperature sweep:** $h_t(e^s)$ and $\mathrm{sp}(s)\,h_t(e^s)$ across initial `head_scale` (their $q_1 = z$ start already places them at effective slope 2 at `head_scale = 1.0`)
