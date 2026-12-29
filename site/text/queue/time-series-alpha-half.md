### Does learning α help zero-shot forecasting?

Freeze $\alpha=0.5$ for both Truncated Power Attention (TPA) and exponential BEA (Exp). Each band uses $Z=\sqrt{\lVert\phi\rVert_1\lVert\phi\rVert_2}$. The learned controls start at the same midpoint and can adjust it per layer, head and band.

| Patch size | Tokens | Model | Learned α control | Fixed α run | Slurm |
|---:|---:|---|---|---|---|
| 8 | 2,048 | TPA | `rd44a39912815` | `r221528cac117` | `60094` |
| 8 | 2,048 | Exp | — | `ra116d74b5c4b` | `60097` |
| 4 | 4,096 | TPA | `r4dbb2ffd08ea` | `rf7071a11679c` | `60092` |
| 4 | 4,096 | Exp | `r62f9dc5c2ea4` | `r4e0c9b84e19c` | `60093` |
| 4 | 2,048 | TPA | `r882c46ea124c` | `r13260f1574ae` | `60095` |
| 4 | 2,048 | Exp | `r4b38d2be81da` | `r481e6da0d945` | `60096` |

**Shared settings** · 107M parameters · seed 11 · 50,000 updates · batch 32 · LOTSA and synthetic series · fused attention on Kennel H100s

Match each setting’s batches, precision, signed query-dependent coefficients and learned QK scales. The 16,384-observation contexts use split products and the 8,192-observation context uses mixed products.

Compare terminal point MASE ratios and weighted quantile loss on 97 GIFT-Eval tasks. Report percentage changes from learned to fixed and task wins within each pair. The original 8-observation patch panel has no learned Exp control, so compare that fixed Exp run with MoS and softmax separately.
