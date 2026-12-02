# Polynomial attention gradient dynamics

Opened 2026-11-26.

Why do degree-eight attention polynomials move away from their initial coefficients, and how does that movement affect the backbone they train with? These Transformer++ diagnostics use the 15-layer width-896 shape and key width 64.

## Experiments

- **Completed · regular query and static.** Two instrumented runs repeated the original query-conditioned and learned-static recipes from initialization. Both recorded signed coefficient gradients before clipping and the actual AdamW updates at every one of 7,570 steps. For the query model this includes each tanh amplitude and offset, and gradient and update norms for its input-projection vectors. Selected batches also have per-query gradient decompositions. [Query run](../../runs/r1422e8000207/) · [Static run](../../runs/r6f55fe172f41/)
- **Completed · exp-prefactored query sum of squares.** Diagnostic `r11215998f5f6` repeated the original recipe with a degree-eight sum of squares applied to the softplus score, an exponential prefactor and peak learning rate 0.002. It recorded training gradients and updates of the two square factors’ generator parameters. It finished all 7,570 updates, with best validation PPL 14.0456 at step 7,500 and terminal PPL 14.0469. [Diagnostic on W&B](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/b1ecbc8cc042446fbcb540a4357b38a1) · [Original training run](../../runs/r39d0469cc122/)
- **Completed · freeze or continue learning the static coefficients.** The first full checkpoint retained from the instrumented static run was at update 1,675, when fixed Taylor already led on validation. A replay of the static recipe (`r14145c364f8c`) produced a checkpoint at update 500 with validation NLL 3.902374 and PPL 49.5198. From this shared checkpoint, Kennel job 16393 (`r3c1d740f28d1`) trained the entire model. Job 16397 (`r8111c7eda7d3`) held the 1,890 polynomial coefficients at their learned values and trained every other parameter. Both resumed from the same AdamW state and data position and followed the original 7,570-step learning-rate schedule through update 2,000. Both reached their best validation PPL on the final update, 19.83580 with continued coefficient learning and 19.84958 with the coefficients frozen. [Shared checkpoint on W&B](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/eb6e2da7cfb5469db8c7a5ebbcec548c) · [Train all parameters](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/a7ececb182634f5bb3bdbca73c8d50ad) · [Freeze coefficients](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/443da0437f424047aae769a5449ecae4)
- **Negative weights and head outputs.** Evaluation `r2b0b5f27937c` uses the shared step-500 checkpoint and both step-2,000 branches. On each head’s original inputs it recomputes the value sum with the negative weights removed, keeps the positive weights at their original magnitudes and applies the learned head RMSNorm. The next layer still receives its ordinary signed-attention output. [Evaluation recipe and measurements](../../runs/r2b0b5f27937c/)
- **Queries at the largest static spikes after warmup.** We replayed the batches at updates 1,676 and 4,279 from their original pre-update checkpoints. The replay follows the coefficient gradient into the affected layer and records the winning query’s position, visible keys, score and output before head RMSNorm. [Replay recipe and measurements](../../runs/r5598c4889939/)
- **First-token weight signs in the learned-static model.** We replayed three clipped optimizer updates and one ordinary update on their original training batches. We also repeated the two previously attributed spike-driving rows with the gradient probe that measured them. [Batch-wide replay](../../runs/r88635b8e2ddb/) · [Attribution replay](../../runs/r64700e9b9c8e/)

### Soft margin on all signed polynomial weights

Opened 2026-12-02. Does discouraging near-zero weights across all causal positions reduce coefficient-gradient spikes and improve validation perplexity? The static and tanh query models keep their signed attention weights. Every visible key contributes to the loss through a quadratic shortfall when the magnitude of its weight falls below a fixed threshold. Keys average within each query, with equal weight for every query, head, layer and sequence.

| Coefficients | Margin run | Signed control | Penalty strength |
| --- | --- | --- | ---: |
| Static | [rf47131b449cd](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-weight-margin/experiments/transformer_pp/runs/rf47131b449cd) | [r6f55fe172f41](../../runs/r6f55fe172f41/) | 291.706 |
| Diagonal tanh query | [r39dcd522342a](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-weight-margin/experiments/transformer_pp/runs/r39dcd522342a) | [r1422e8000207](../../runs/r1422e8000207/) | 272.161 |

Both train from Taylor initialization, with degree eight, key width 64, 455 warmup updates, and 7,570 total updates. Per-head thresholds come from the signed models' step-7,500 checkpoints, at twice the head RMSNorm floor divided by median value RMS. The strength targets a 10% median auxiliary-to-LM bias-gradient norm ratio across three eight-sequence slices of ordinary control batches. The run recipes use max-abs arithmetic for the same head RMSNorm. In addition to the usual gradient records, the probes record the fraction of weights inside the margin, how often head outputs reach the RMS floor, and the largest LM bias-gradient contributions in query-position bins starting at 0, 1, 16, 128, and 512. Validation NLL and PPL exclude the auxiliary loss.

Both passed the B200 pilot and checkpoint-resume check. On paired full updates, enabling the exact penalty increased static time from 1.44 to 1.88 seconds and query time from 1.59 to 2.00 seconds. [Static training](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/88eeb8c95a664a3fabc9b9672908ccdd) · [Query training](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/8dfd0e1c582a46bb8d51fed5e857ba78)

### Absolute polynomial weight at the first token

Opened 2026-12-02. Does preventing the single attention weight at position zero from reversing its value vector improve validation PPL or change gradient spikes? At every head, the first output is $|p(s_{00})|v_0$ before head RMSNorm. Later queries use the signed polynomial on every visible key, including key zero.

| Coefficients | First-token absolute weight | Signed control |
| --- | --- | --- |
| Static | [r49947b1736bc](https://github.com/rafaelhanashiro/functional-memory/tree/codex/static-query-first-abs/experiments/transformer_pp/runs/r49947b1736bc) | [r6f55fe172f41](../../runs/r6f55fe172f41/) |
| Tanh query | [r57ecaf21abb1](https://github.com/rafaelhanashiro/functional-memory/tree/codex/static-query-first-abs/experiments/transformer_pp/runs/r57ecaf21abb1) | [r1422e8000207](../../runs/r1422e8000207/) |

Each run trains from the same initial parameters and positive degree-eight Taylor weights as its signed control, on the same data order and 7,570-update schedule. Each records coefficient gradients and optimizer updates, plus the fraction of sampled first-token polynomials below zero per layer and head. The new runs evaluate head RMSNorm with max-abs prescaling. The signed controls evaluated the same function with plain arithmetic, so floating-point rounding can differ.

### Additive and multiplicative query residuals

Opened 2026-12-01. At the same initial attention weights, does multiplying a query polynomial by the exponential change which scores drive the coefficient updates? What does a learned query-dependent constant contribute to each form?

All five runs use seed 42, degree eight, key width 64 and the same 7,570-update Transformer++ recipe. The residual is initialized to zero and the projections for orders 1 through 8 match across all five runs. For a fixed constant the residual has no degree-zero parameter. A learned constant adds a zero-initialized query-dependent degree-zero coefficient inside the residual.

| Attention weight | Fixed constant | Learned constant |
| --- | --- | --- |
| Taylor plus residual | `rbda53543dfea` (completed control) | [r093a573c3273](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/848c76f9b2b947c1816d1fc14c8027f2) |
| Exp plus residual | [r22d96f7bc1f9](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/faa1b2d0d8ed4ca09dd4231aa7109a02) | [r88183b116ac0](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/281cb080e4c04ca683b3865cab7b22b3) |
| Exp times (1 + residual) | [r8c7a76814dc0](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/f7e097276c7a498f95cec1d29d042d47) | [rfa8c7e41d477](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/674bbf44b1d74d95b45b231a8cb8031d) |

The original additive exp run is `r264b770b2b7f`. The five instrumented runs record the pre-clip coefficient gradients and AdamW displacements at every update. At updates 1, 2, 10, 25, 50, 100, 200, 455, 1,000, 1,500, 2,000, 4,000, 6,376 and 7,500, and at retained gradient events, a probe uses the first two sequences of the training batch, 16 evenly spaced query positions, all heads in layers 0, 1, 7 and 14, and every causal key in each sampled row. Signed and absolute contributions to each bias and amplitude gradient are grouped by raw score, with edges at −4, −2, −1, 0, 1, 2 and 4. The sampled loss averages over these two full sequences. Native readout gradients check the keywise reconstruction. Each probe also measures the weight change from the actual coefficient update with the pre-update input activations and scores held fixed.

### First-token gradients with squared and additive query polynomials

How often does the output at the first token fall below the head RMSNorm floor, and how strongly does the loss respond to the learned coefficients on those tokens? Each run trains the full Transformer++ model from the same seed and packed data stream. The degree is eight, the score input is raw, and there is no prefactor. All five use the max-abs evaluation of per-head RMSNorm, including the repeat of the historical raw SoS model.

The four matched runs begin with the same attention weight $H_0(s)=T_4(s/2)^2$, where $T_4$ is the degree-four Taylor polynomial for the exponential. The direct model learns all nine octic coefficients. The additive model has two independent query-conditioned octics, each initially contributing half of $H_0$. The single square starts with the quartic $T_4(s/2)$. The matched sum of squares starts with a quartic and a cubic whose squares sum to $H_0$, with both branches active. The separate raw SoS reference uses its original degree-eight Taylor initialization. Each run uses one seed, and the parametrizations have different numbers of trainable coefficient generators.

| Run | Experiment ID | Kennel job |
| --- | --- | ---: |
| Raw SoS, original Taylor initialization | [r5ce4f8cdef39](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/r5ce4f8cdef39) | 22090 |
| Single squared quartic | [rce5856ce950a](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/rce5856ce950a) | 22091 |
| Sum of two query polynomials | [r1890858c00ff](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/r1890858c00ff) | 22092 |
| Direct query polynomial | [r119a33436bf9](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/r119a33436bf9) | 22093 |
| Raw sum of two squares | [rfa23b02c0d63](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/rfa23b02c0d63) | 22094 |

Every training update records the number of first-token outputs below the floor, the number observed, and the minimum pre-RMSNorm RMS for each layer and head. The threshold is $\mathrm{RMS}(z)<\sqrt{\epsilon}=0.001$. The same update records the global gradient norm before clipping, the clip multiplier, the signed bias and amplitude gradients and their AdamW displacements, and input-projection gradient and displacement norms.

Full-batch probes at fixed updates, including 5,117, three seeded ordinary updates, and retained gradient events record the score, branch values, weight, native output RMS, and coefficient sensitivities for every first-token head. Each retained event also has a neighboring batch evaluated at the same pre-update parameters. The probes record the weight recovered from the native first-token output alongside the weight reconstructed from coefficients. This allows comparison near roots where FP32 polynomial expansion can change the sign of a tiny weight. Validation perplexity and coefficient snapshots track how these local effects relate to training.

The [step-5,117 replay](../../runs/r7223ac463a5d/) restores the recorded optimizer and pre-update model, verifies the packed batch and RNG, and measures the signed first-token weight from each native head output and its own value vector. It also measures the cosine between the two outputs after head RMSNorm. The saved pre-update output for the spike-driving token matches exactly. On an H100 PCIe the replayed pre-clip gradient norm was 5.670, compared with 5.533 in training on an H100 SXM. The post-update counts and angles describe the replay. An update's gradient is computed before its endpoint sign changes can be observed.

In the learned-static model, saturated first-token weights changed sign on all four tested updates. This happened even at the ordinary update, where the gradient norm was 0.137. Both previously attributed heads started below the RMSNorm floor. The one driving update 1,676 crossed from a small negative weight to a large positive weight. The one driving update 4,279 stayed positive. At 1,676 the gradient-attribution probe reproduced the archived starting RMS of 0.0000345, while a forward-only probe gave 1.749 on the same four sequences. The compiled probe affected the observed starting weight even with microbatch size held fixed. The two targeted replays reproduced the original static-coefficient AdamW displacements to within 0.04% relative L2 error. Their post-update weights and directions describe these replays. [Same-batch counts](../../runs/r88635b8e2ddb/) · [Matched spike rows](../../runs/r64700e9b9c8e/)

## Measurements and results

<!-- BEGIN GENERATED RESULTS -->

### Training perplexity

| Completed training run | Run ID | Validation-best PPL (step) | Terminal PPL (step) |
| --- | --- | ---: | ---: |
| Static, original | [r9c69dd7cfc8d](../../runs/r9c69dd7cfc8d/) | 14.2942 (7,500) | 14.2985 (7,570) |
| Static, gradient diagnostic | [r6f55fe172f41](../../runs/r6f55fe172f41/) | 14.3516 (7,500) | 14.3551 (7,570) |
| Query-conditioned, original | [r25fffc16c2f3](../../runs/r25fffc16c2f3/) | 14.3228 (7,500) | 14.3278 (7,570) |
| Query-conditioned, gradient diagnostic | [r1422e8000207](../../runs/r1422e8000207/) | 14.3134 (7,500) | 14.3160 (7,570) |
| Fixed Taylor control | [ra7ee8a4b2544](../../runs/ra7ee8a4b2544/) | 14.2183 (7,500) | 14.2231 (7,570) |
| Exp-prefactored query SoS, original | [r39d0469cc122](../../runs/r39d0469cc122/) | 14.0014 (7,500) | 14.0088 (7,570) |

### How the coefficients moved

For each static checkpoint, $u_r=r!c_r$ initially equals one. The table averages each selected order over all 210 layer/head pairs. For the query diagnostic, each layer, head and order has a mean and standard deviation of $r!c_r(x)$ across the 2,048 positions in the same held-out sequence. The last two columns are the median absolute departure of those means from one and the median of those standard deviations.

| Update | Static $u_4$, original / repeat | Static $u_7$, original / repeat | Query median mean shift | Query median within-sequence SD |
| ---: | ---: | ---: | ---: | ---: |
| 400 | 0.969 / 0.970 | 1.065 / 1.064 | 0.050 | 0.012 |
| 1,500 | 0.879 / 0.879 | 1.228 / 1.228 | 0.092 | 0.048 |
| 7,500 | 0.812 / 0.809 | 1.402 / 1.407 | 0.159 | 0.097 |

### Contributions from negative attention weights

Each checkpoint uses the same 32 packed validation sequences with 2,048 query positions each. Negative absolute mass share is the sum of absolute negative weights divided by the sum of all absolute weights. Pooled mass share uses one ratio across all entries. Mean row mass share gives equal weight to each head/query row with positive absolute mass. For each head and query, $z=z_++z_-$ is the ordinary attention output, split into contributions from positive and negative weights. The vector RMS column pools squared norms before taking their ratio $\sqrt{\sum\|z_-\|^2/\sum\|z\|^2}$. We remove negative weights locally while keeping the remaining weights, values and incoming activations fixed. With the checkpoint’s head RMSNorm $R$, the final two columns give the mean relative displacement $\|R(z_+)-R(z)\|/\|R(z)\|$ and the fraction above 10%, each over head/query outputs with nonzero denominator.

| Checkpoint | Negative entries | Pooled negative mass share | Mean row mass share | Negative/full vector RMS | Mean post-RMSNorm change | Queries with change >10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared checkpoint (step 500) | 24.13% | 3.042% | 4.951% | 2.152% | 4.658% | 9.149% |
| Trainable coefficients (step 2,000) | 28.71% | 1.975% | 6.047% | 1.46% | 5.778% | 10.34% |
| Frozen coefficients (step 2,000) | 22.95% | 0.02885% | 3.165% | 0.007547% | 3.113% | 5.688% |

### Queries at the two largest static gradient spikes after warmup

The 455-update warmup is excluded when ranking these spikes. Each replay uses the frozen pre-update checkpoint and all 256 original packed sequences. For the selected coefficient, the table reports the query with the largest absolute gradient contribution. Sequence, layer, head and query indices start at zero. The final column divides that query’s absolute contribution by the sum of absolute contributions from all queries for the same coefficient.

| Update | Layer / head / degree | Sequence in batch | Query position | Visible keys | Score at largest gradient contribution | Pre-RMSNorm output RMS | Query share of absolute coefficient gradient |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,676 | 4 / 10 / 8 | 2 | 0 | 1 | -9.24447 | 3.45e-05 | 98.60% |
| 4,279 | 2 / 12 / 1 | 186 | 0 | 1 | -1.62490 | 3.15e-05 | 99.99% |

### Historical output minima and gradient clipping

A window counts once if any native head output had RMS below $\sqrt{\epsilon}=0.001$ before head RMSNorm. The minimum spans all training windows. Clipping refers to the full-model gradient on individual optimizer updates.

| Historical model | Windows below the RMS floor | Minimum pre-RMSNorm head output RMS | Clipped updates after step 1,500 |
| --- | ---: | ---: | ---: |
| Raw query SoS ([reeefbcc19abf](../../runs/reeefbcc19abf/)) | 24/28 | 4.11188e-07 | 1/6,070 |
| Direct query polynomial ([r1422e8000207](../../runs/r1422e8000207/)) | 28/28 | 3.19453e-07 | 6/6,070 |

Both models reached the RMSNorm floor. Historical training telemetry pools positions, heads and updates. First-token incidence and gradient sensitivity conditional on entering the floor require measurements on individual head outputs.

### First-token weight signs across the query spike update

The replay evaluates the same 256 packed sequences immediately before and after optimizer update 5,117. Counts include each sequence, layer and head at the first token. Repeated first-token IDs contribute once per occurrence.

Across the batch, **15 of 53,760** first-token observations changed weight sign. At both endpoints, **53,753** observations had pre-RMSNorm head output RMS $\ge 10\sqrt{\epsilon}$. Among those saturated observations, **12** changed weight sign.

| First-token observation | Weight before | Weight after | Pre-RMSNorm RMS before | Pre-RMSNorm RMS after | Output cosine, before vs. after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spike row | +2.34739e-05 | -5.90637 | 0.000157998 | 40.5711 | -0.998970 |
| Saturated crossing (sequence 73, layer 9, head 11) | -0.180229 | +0.836851 | 1.37732 | 7.50076 | -0.997564 |

### First-token weight signs on an ordinary query update

On ordinary optimizer update 7,500, the pre-clip gradient norm was 0.1271 and the clipping multiplier was 1. Among 53,760 first-token outputs across 256 sequences (194 distinct first-token IDs), 9 changed weight sign. Of 53,758 outputs with pre-RMSNorm RMS at least $10\sqrt{\epsilon}$ at both endpoints, 9 changed sign.

For sequence 197 (token ID 4045), layer 2, head 12, the projected weight changed from -3.61137 to +3.58865. The native output RMS changed from 39.6972 to 39.4476.

The unchanged-state control at update 6,376 re-evaluated the archived pre-update checkpoint on its original batch. All 53,760 projected signs agreed. 51,741 weights were bit-identical across the two forward evaluations.

### First-token weight signs across static optimizer updates

Each replay measures the same first token and head in every sequence of the original batch before and after one optimizer update. Each occurrence counts separately. Gradient norms and clip scales come from the original training updates. An output is saturated here when its pre-RMSNorm RMS is at least 10 times the floor of 0.001.

| Update | Type | Pre-clip gradient norm | Clip scale | Sign flips / all observations | Sign flips / saturated at both endpoints |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1,676 | Spike | 21.98 | 0.04549 | 512 / 53,760 | 506 / 53,751 |
| 4,279 | Spike | 4.728 | 0.2115 | 44 / 53,760 | 44 / 53,758 |
| 6,376 | Spike | 2.018 | 0.4956 | 33 / 53,760 | 33 / 53,760 |
| 7,501 | Ordinary | 0.137 | 1 | 4 / 53,760 | 3 / 53,759 |

Earlier gradient replays identified the first-token coordinates below. The batch-wide forward pass used 16 sequences per microbatch. The targeted forward and gradient-attribution probes use four, matching the original attribution microbatch. Each probe compares the archived pre-update state with the state after replaying that optimizer step. Cosine compares the head outputs after RMSNorm.

| Update | Sequence, layer, head | Capture | Weight before → after | Output RMS before → after | Started below floor? | Output cosine |
| ---: | --- | --- | ---: | ---: | --- | ---: |
| 1,676 | 2, 4, 10 | Batch-wide forward | -0.960021 → +251935 | 1.74926 → 646850 | No | -0.722685 |
| 1,676 | 2, 4, 10 | Targeted forward | -0.960021 → +250310 | 1.74926 → 642599 | No | -0.722932 |
| 1,676 | 2, 4, 10 | Gradient attribution | -1.89576e-05 → +250310 | 3.45434e-05 → 642599 | Yes | -0.723070 |
| 4,279 | 186, 2, 12 | Batch-wide forward | +6.96257e-06 → +232.976 | 3.15027e-05 → 668.309 | Yes | 0.968304 |
| 4,279 | 186, 2, 12 | Targeted forward | +6.96257e-06 → +231.417 | 3.15027e-05 → 660.983 | Yes | 0.968296 |
| 4,279 | 186, 2, 12 | Gradient attribution | +6.96257e-06 → +231.417 | 3.15027e-05 → 660.983 | Yes | 0.968296 |

At 1,676 the attribution probe reproduced the archived winning row and its starting RMS of 3.45434e-05.

At 4,279 the attribution probe reproduced the archived winning row and its starting RMS of 3.15027e-05.

### Attention-output rotations throughout the context

At each packed position we compare the same head on the same sequence before and after optimizer update 7,501. Each angle uses the head's complete value sum after its learned RMSNorm and before the heads are concatenated and projected. Counts include all 15 layers and 14 heads for each of 256 sequences. A zero vector at either endpoint has no defined angle.

| Query positions | Head outputs with defined angles | Median | 99th percentile | Largest angle | Rotations >90° (per million) | Rotations >175° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First token | 53,760 | 0.278° | 0.831° | 179.64° | 4 (74.4) | 4 |
| All later tokens | 110,046,720 | 0.631° | 2.14° | 159.66° | 299 (2.72) | 0 |

![Head-output rotations by packed query position at static update 7,501](static_position_rotations.png)

<!-- END GENERATED RESULTS -->

At both static spikes, the query with the largest contribution for the selected coefficient was the first token in its sequence. It could attend only to itself, so the entire head output was one value vector multiplied by a polynomial weight near zero. The measured output RMS was about thirty times below the head RMSNorm stabilization scale of 0.001. In this range, changing the weight changes the normalized output’s magnitude even if its direction stays fixed.

Both native output RMS values reproduce the minimum recorded for the corresponding layer during training. The full replays reproduce the archived probe losses, with peak coefficient-gradient magnitudes within 0.11% at update 1,676 and 2.81% at update 4,279. At 1,676 the absolute magnitudes of the polynomial terms sum to about 5,014, so rounding affects the tiny reconstructed weight. The table uses the output from the native attention kernel. The gradient shares refer to the selected coefficient in each head.

The query and static repeats reversed their original PPL ordering at the same seed. Across both static runs, the fourth-order coefficient fell and the seventh-order coefficient rose as training progressed. In the query repeat, the typical mean coefficient had moved roughly four times as far from Taylor at update 400 as its standard deviation across queries. The across-query spread grew relative to this shift over the course of training.

At step 2,000, removing negative weights changed the normalized output more in the trainable arm on all 32 matched sequences. Averaged within a sequence, the relative output change ranged from 5.02% to 6.47% with trainable coefficients and from 2.63% to 3.90% with frozen coefficients. Pooling raw weight magnitudes gives especially large heads more influence. In the frozen arm, one layer/head pair supplied 75.0% of all absolute weight mass. Giving each query/head equal weight is informative here because the model applies RMSNorm separately to each head output.

The evaluation reproduced the original negative-entry fractions on the first validation sequence at all three checkpoints. Reconstructing the complete signed sum changed the normalized output by less than 0.0002% on average relative to the native Mosaic kernel for each checkpoint. The ablation measures a local change before the output projection. Its effect on prediction loss was not evaluated.

### Large rotations beyond the first token

Across the full context, 299 of 110,046,720 later-token head outputs turned more than 90° after head RMSNorm. Every one had pre-RMSNorm RMS at least ten times the floor at both endpoints. The largest later-token rotation occurred at position 858 in sequence 110, layer 3, head 10. Its raw value sum turned 176.55°, and its normalized output turned 159.66°. The head's learned per-channel gains can change the angle. Before RMSNorm, 751 later-token head outputs turned more than 90° and six turned more than 175°. These paired directions reflect changes in the full optimizer update, including upstream activations, scores and values. They do not isolate the effect of a single key's weight. [All-position replay](../../runs/rfab03cf9c439/)

The full-position capture and the earlier first-position capture each found four first-token rotations above 90°, with two at the same sequence, layer and head. The all-position update reproduced the recorded pre-clip gradient norm to within 0.002% and the static-coefficient AdamW displacements to within 0.264% relative L2. The angles describe the replayed step.

### Head rotations and predictions on ordinary static update 7,501

![Head-output rotations and next-token distribution changes at update 7,501](static_quiet_update.png)

The full-model gradient norm was 0.137 on this unclipped update. Four of 53,760 first-token head outputs reversed direction on three of the 256 sequences. Three reversals had output RMS at least ten times the floor at both endpoints. The fourth ended at four times the floor. The four reversals accounted for 86.5% of the summed squared change in head outputs after RMSNorm across all first tokens, layers and heads.

The left panel follows each affected sequence across layers. Each angle compares the concatenated normalized head outputs before and after the update, just before the output projection. Dots locate individual head weight sign changes. The right panel compares next-token predictions on those same three inputs with the other 253. The horizontal axis is the KL divergence from the pre-update distribution to the post-update distribution, in nats. The three sequences with an archived flip ranked first, third and sixth among all 256 by KL divergence. Sequence 6 had the largest shift (0.0440 nats, compared with the batch median of 0.000463), and its most likely next token changed. Its observed next token became less likely (NLL rose by 0.198 nats). The observed tokens in sequences 143 and 103 became more likely (NLL fell by 0.177 and 0.093 nats). Mean first-token NLL fell by 0.0117 nats across the batch.

The prediction replay reproduced the four archived sign changes and recorded three more, on three other sequences. In that replay all seven crossings exceeded ten times the floor at both endpoints. The figure keeps the three sequences selected by the earlier head measurement fixed. These results show a local change in predictions on one ordinary training update. The full optimizer step changed all parameters, and each distribution uses only the first token as context. This comparison cannot isolate the effect of changing any single head or establish how frequently such changes occur. [Prediction replay and per-sequence measurements](../../runs/r78d3f78617e0/)

### Weights at fixed negative scores over training

We evaluated each of the 210 learned head polynomials at the same three scores at every recorded validation step. Holding the score fixed isolates how the coefficients changed its weight, even as the query and key projections changed during training. At a score of −1, the median weight stayed positive. At −4 it began at +0.530 under Taylor, reached −0.865 at step 500 in the original static run, and finished at −2.193. The instrumented repeat finished at −2.399.

![Median weight at scores −1, −2 and −4 over training in the two learned-static runs](negative_score_trajectories.png)

At the final update, only 4 of 210 heads in the original run assigned −4 a weight smaller in magnitude than one tenth of the head’s weight at score zero, $|P(-4)|<0.1|P(0)|$. For 177 heads the weight was below $-0.1|P(0)|$. The corresponding counts in the repeat were 2 and 176. Each head contributes equally here regardless of how often its queries produce that score.

The repeat also saved individual training examples. In the probe immediately before update 7,500, all 425 observed query–key pairs with scores in $[-3.25,-2.75)$ had negative weights, with a median of −1.72. This count uses the peer rows of the static-coefficient gradient probe, deduplicated across polynomial orders by layer, head, sequence and query position, and includes only causal keys. The probe samples four layers and chooses peers at the same head and query position as high-gradient examples. This sample establishes that real tokens encountered these weights. A population frequency would require representative rows. [Probe archive in the run record](../../runs/r6f55fe172f41/record.json)

## Open question

The arms agreed within 0.00001 nats per token after the first update. The arm with trainable coefficients had lower validation loss at each evaluation from step 1,200 through 2,000, finishing ahead by 0.01378 PPL (0.000694 nats per token). Would this small terminal advantage repeat from another seed or another fork point?

The training trajectories alone cannot establish which updates caused the final performance difference. Each recipe used one seed.

Does subtraction at negative scores improve predictions for the trained static checkpoint? A paired validation evaluation can zero weights only where both the score and its learned weight are negative and propagate the change through subsequent layers.

## Regeneration

From the repository root, run `python -m experiments.transformer_pp.staging.polynomial_gradient_dynamics.report`. The [selection](selection.yaml) pins completed measurements and their source runs. The tables use the compact metrics, best-validation and completion records. The detailed per-step arrays are retained with the corresponding runs on Kennel.

Run `python -m experiments.transformer_pp.staging.polynomial_gradient_dynamics.plot_negative_score_trajectories` to regenerate the fixed-score figure and print the final head counts.

Run `python -m experiments.transformer_pp.staging.polynomial_gradient_dynamics.plot_static_quiet_update` to regenerate the head-rotation and prediction figure from the selected run.

Run `python -m experiments.transformer_pp.staging.polynomial_gradient_dynamics.plot_static_position_rotations` to regenerate the angle-by-position figure from the selected all-position replay.

On Kennel, the intermediate head-angle summary can also be regenerated from the retained native vectors. Run the following in the primary checkout.

```bash
python -m experiments.transformer_pp.staging.polynomial_gradient_dynamics.plot_static_quiet_update --summarize \
  experiments/transformer_pp/runs/r78d3f78617e0 experiments/transformer_pp/runs/r88635b8e2ddb
```
