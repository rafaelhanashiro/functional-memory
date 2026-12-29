### Do intermediate degrees help TPA more than MoS?

Add degrees 2 and 4 to the two-band models (1 and 8). Compare the drop in validation perplexity (PPL) for Truncated Power Attention (TPA) and the mixture of softmaxes (MoS), separately for each normalization.

| Model | Normalization | Two-band control | Best PPL | Final PPL | Four-band run | Slurm |
|---|---|---|---:|---:|---|---|
| TPA | Geometric | `r40e9f98b1a61` | 13.5046 | 13.5083 | `rab6f785ae396` | `60056` |
| MoS | Geometric | `rda005e7a8cef` | 13.5205 | 13.5237 | `r1aaf0b08cd55` | `60057` |
| TPA | L1 | `r1ff77fb7a8da` | 13.5120 | 13.5165 | `r34cefbd6e5e8` | `60058` |
| MoS | L1 | `r30614466ffc2` | 13.5986 | 13.6039 | `r781121c37766` | `60059` |

All four controls reached their best validation PPL at step 7,500. Compare final PPL at step 7,570. The L1 controls used split precision. The geometric controls and all four new runs use mixed precision.

**Transformer++ on Kennel** · 15 layers · width 896 · $d_K=64$ · seed 42 · peak LR 2× (0.002) · fused attention

Each head shares one learned QK log gain across degrees, initialized at $-\ln 4$. The signed affine coefficients start at one for degree 8 and zero for the others. Geometric normalization learns a separate $\alpha$ for each layer, head and degree, starting halfway between L1 and L2.

**How much do the new degrees contribute?** At the final evaluation, measure the PPL cost of removing each degree alone and of removing 2 and 4 together. During training, track pairwise cosine similarities, how well degrees 1 and 8 reconstruct 2 and 4, signed coefficients, output contributions and learned $\alpha$ values.
