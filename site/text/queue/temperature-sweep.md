### Temperature sweep

*Updated 2026-12-14 at 22:48 EST.*

Sweeping initial QK RMSNorm per-head scale (`qk_norm_head_scale_initial`, i.e., $\gamma_h(0) = \log c$ on $s' = \exp(\gamma_h)\, s$) and query-dependent temperature (`qk_norm_token_scale: cosine` and `tanh`), at $d_K = 64$, learning rate ×2. Motivated by plain `exp` jumping from 14.212 to 14.068 when initialized at `head_scale = 2.0`. The finished runs are on the [Temperature](runs-temperature.html) page.

#### Finished

- Fixed log-hinge `(1, 2, 0)`, $e^s + e^{2s}$, `fused`, learning rate ×2, $d_K = 64$ (`rec5998f885b5`, 14.072; Kennel, branch `ag/static-poly-diagnostics`)

#### Planned / future (not yet queued)

- **Higher `exp` temperature:** initial `head_scale = 6.0` *(not needed: `3.0` and `4.0` already degraded monotonically to 14.151 and 14.234)*
- **Regular raw polynomials** *(deferred for another cluster)*: temperature sweep on direct static and query polynomials ($m = 8$ or $12$) and raw-$s$ SoS without prefactor ($m = 12$) at moderate initial `head_scale` ($\approx 1.25\text{--}1.5$, checking negative-tail stability)
- **Static softplus-prefactor SoS:** static $\mathrm{sp}(s)\,h(\mathrm{sp}(s))$ at initial `head_scale = 2.0`
- **Query-dependent temperature** (`tanh` / unconstrained linear readout on poly & SoS; `cosine` on both polynomials and four SoS kernels finished on ORCD above)
- **Base learning rate (×1) and normalized softmax checks:** `exp` (×1) and normalized softmax (×1 and ×2) at initial `head_scale = 2.0`
- **Exp-input SoS ($z = e^s$) temperature sweep:** $h_t(e^s)$ and $\mathrm{sp}(s)\,h_t(e^s)$ across initial `head_scale` (their $q_1 = z$ start already places them at effective slope 2 at `head_scale = 1.0`)
