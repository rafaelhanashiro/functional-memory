### Polynomial gradient dynamics

How do attention coefficients and the backbone adapt to each other during training? These Transformer++ diagnostics use degree eight and $d_K=64$. [Runs and measurements](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/staging/polynomial_gradient_dynamics)

#### Matched-initialization runs submitted on November 30

Four degree-eight models start with the same attention weight $T_4(s/2)^2$ and learn it with different parameterizations. Each run counts first-token heads below the RMSNorm floor at every update and measures coefficient gradients on sampled batches.

- Single squared quartic · [rce5856ce950a](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/rce5856ce950a) · Kennel 22091
- Sum of two query polynomials · [r1890858c00ff](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/r1890858c00ff) · Kennel 22092
- Direct query polynomial · [r119a33436bf9](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/r119a33436bf9) · Kennel 22093
- Raw sum of two squares · [rfa23b02c0d63](https://github.com/rafaelhanashiro/functional-memory/tree/codex/poly-floor-dynamics/experiments/transformer_pp/runs/rfa23b02c0d63) · Kennel 22094

#### First-token absolute weights · December 2

Does preventing a first-token weight from reversing its value vector change PPL or gradient spikes? Both runs train from their signed control's Taylor initialization. They use $|p(s_{00})|$ at position zero and signed $p(s)$ for all later queries. The diagnostics track how often the underlying first-token polynomial is negative in each head. [Static · r49947b1736bc](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/6057056509b0481b894ffb50432e68b1) · [Query · r57ecaf21abb1](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/e1a06661bb4e418ea4312a8a1fcfcece)

#### Soft margin on all signed weights · December 2

Two runs train signed degree-eight attention with a soft penalty on small weight magnitudes at every visible query–key pair. The penalty strength was calibrated on each signed control. Position-resolved diagnostics track small weights, pre-RMSNorm floor hits and coefficient gradients. [Static · Kennel 23572](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/88eeb8c95a664a3fabc9b9672908ccdd) · [Query · Kennel 23573](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/8dfd0e1c582a46bb8d51fed5e857ba78)

#### Finished

- **Head-output rotations across all 2,048 positions on ordinary static update 7,501.** After head RMSNorm, four first-token head outputs turned more than 175°. At later positions, the median rotation was 0.63°, 299 of 110 million exceeded 90°, and the largest reached 159.66°. [Full-context measurements](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/staging/polynomial_gradient_dynamics#attention-output-rotations-throughout-the-context)

- **Predictions around sign flips on ordinary static update 7,501.** Four first-token head outputs reversed on three inputs while the full-model gradient norm was 0.137. Those inputs ranked first, third and sixth among 256 by change in the predicted next-token distribution. The largest shift changed the most likely token. The prediction replay reproduced those flips and detected three more on other inputs. [Figure and measurements](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/staging/polynomial_gradient_dynamics#head-rotations-and-predictions-on-ordinary-static-update-7501)

- **First-token sign changes in the learned-static model.** On all three clipped updates and one ordinary update, some weights changed sign while their head output RMS exceeded ten times the RMSNorm floor at both endpoints. The two heads previously traced to large coefficient gradients both started below the floor. The head at update 1,676 changed sign. The head at 4,279 stayed positive. [Batch-wide replay](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/runs/r88635b8e2ddb) · [Spike-driving heads](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/runs/r64700e9b9c8e)

- **One-update sign reversals at the first token.** At an ordinary update (7,500), a matched direct-query head's effective weight went from −3.611 to +3.589 while its pre-RMSNorm output RMS stayed near 40. The full-model gradient norm was 0.127. In a separate replay of the original query spike (5,117), 12 first-token heads switched signs with both endpoints above ten times the RMSNorm floor, and their normalized output directions reversed. [Ordinary update](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/runs/r19b266ac9624) · [Spike replay](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/runs/r7223ac463a5d)

- **Freeze or continue learning the static coefficients.** From the same step-500 checkpoint, continuing to train all parameters (`r3c1d740f28d1`) reached **19.83580** validation PPL at step 2,000. Freezing the learned coefficients and training everything else (`r8111c7eda7d3`) reached **19.84958**. Both arms reached their best validation PPL on that final update. [Train all parameters](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/a7ececb182634f5bb3bdbca73c8d50ad) · [Freeze coefficients](https://wandb.ai/rafah-massachusetts-institute-of-technology/functional-memory/runs/443da0437f424047aae769a5449ecae4)

#### Bottom-up experiments

Three comparisons finished on Kennel on November 30. [Bottom-up results](https://github.com/rafaelhanashiro/functional-memory/tree/main/results/bottom_up)

- **Single head with fixed scores (12 runs).** Given scores 0, 1 and 2, can one head learn how much weight to give each score from sampled colors? Both heads learned the 1, 3, 9 rule. For the 1, 9, 9 rule, the degree-four polynomial learned average relative weights of **1, 9.05, 8.95** across three seeds. The exponential learned **1, 1.97, 3.89**.
- **Tag matching in a language model (4 runs).** Each model had to learn which tags matched the query as well as how to weight them. Exp with per-head RMSNorm had lower overall error on both rules. On the rule where each match triples the weight, switching the query from A to B barely changed the models’ preference between the two single-tag colors on average. [Tag-matching results](https://github.com/rafaelhanashiro/functional-memory/tree/main/results/bottom_up/tag_evidence)
- **Token-pair lookup (4 runs).** Does reversing a query pair reverse the attention scores used to retrieve its value? All four models guessed the same value on every held-out lookup (12.35% accuracy), leaving the question open. [Pair-lookup results](https://github.com/rafaelhanashiro/functional-memory/tree/main/results/bottom_up/pair_lookup)
