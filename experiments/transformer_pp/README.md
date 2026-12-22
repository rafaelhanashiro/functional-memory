# Transformer++

How do attention variants perform under the Transformer++ recipe, and how do their
comparisons change with the training-token budget and the model shape? Both are per-run
settings: the reference is the 15-layer width-896 model at 1× Chinchilla (about 4B tokens),
and [the recipe rules](#model-shapes-and-token-budgets) derive every other run's batch and
schedule.
This self-contained study owns its [recipe](recipe.yaml), [run index](runs.csv),
[membership](sweep.yaml), and [results](results/README.md), including exploratory
diagnostics. Reusable model, attention, data, optimizer, and runtime code live in
the [Transformer scaffold](../../scaffolds/transformer/README.md).

## Reference recipe

![Transformer++ reference recipe with learned per-head QK score scaling](recipe.png)

The pretraining reference has 15 layers, width 896, 14 query/KV heads of width 64,
SwiGLU width 2304, context 2048, vocabulary 32,000, untied embeddings, and RoPE
theta 10,000, with no biases or dropout. Normalized softmax has 198,440,146 parameters.
The canonical QK setup is RMSNorm with a learned positive score scale for every
layer and head (`model.qk_norm_head_scale: true`). Q and K retain independent
per-layer, 64-channel RMSNorm gain vectors shared across heads. After normalization
and these gains, Q is multiplied by `alpha = exp(gamma)` before RoPE; K receives
no additional scalar. Scores retain division by sqrt(64), so each head's scale
multiplies the score once. The 210 head log scales start at zero, making every
initial multiplier one; the channel gains also start at one. Both are shared
across sequences and query positions and excluded from weight decay.
Normalization statistics, master parameters, and optimizer state use FP32;
computation uses BF16.

New pretraining runs use this setup. Historical run configurations and checkpoint
resumptions retain their recorded normalization; changing the canonical recipe
does not change those experiments. The architecture and optimizer below otherwise
retain the established recipe, including its previously selected learning rate.

Unnormalized kernels normalize each head's output with per-head RMSNorm
(`model.attention_output_scaling: head_rms_norm`). New runs evaluate it with the max-abs prescale
(`model.attention_head_rms_prescale: max_abs`, which `scaffolds.records create` and the continuation launcher
write): each token and head's output is divided by its largest magnitude, at least one, before the normalization.
It is the same function, and its FP32 gradient is exact to rounding wherever FP32 holds the gradient itself (its
elements are of size cotangent / output RMS: to an RMS of 1e30 for a cotangent of 1e-4); the plain evaluation's
gradient degrades once a head's output RMS passes about 3e13 and loses its projection term from 9e14
([scaffold](../../scaffolds/transformer/README.md#unnormalized-output-scaling)). Historical runs and their
resumptions keep their recorded evaluation, as do coefficient fits, oracles and distillations, which run their
parent's recipe. The study's adapters compare a run with its pinned partner without this setting
(`scaffolds.transformer.acceptance.comparison_recipe`), so a run takes it whatever its partner trained with, and
`runs.csv` lists it (`attention_head_rms_prescale`).

Linear and embedding weights use a Gaussian with underlying standard deviation
0.02, truncated to [-0.04, 0.04] without variance compensation. Attention output
and FFN down projections additionally scale by 1/sqrt(2 × layers), 1/sqrt(30) at the
reference's 15 layers. AdamW uses betas
(0.9, 0.95), epsilon 1e-8, global gradient clipping at 1, and weight decay 0.1,
excluding embeddings, normalization gains, biases, and attention coefficients.
The untied output head decays.

The reference uses shuffled, EOS-packed FineWeb-Edu data tokenized with the
Llama-2 tokenizer, seed 42, and global batch 256. Its token budget is 1× Chinchilla:
7,570 updates (3,968,860,160 prediction tokens). Peak LR is 0.001, with 455 warmup
updates and cosine decay to 0.0001 over the run. Validation uses 9,961,472 tokens every 100 updates through
1,500, then every 500 and at the final update. Individual diagnostic recipes
specify their own fitting objective, trainable parameters, and stopping rule.

### Model shapes and token budgets

The study fixes the recipe's rules, not their values. Model shape and token budget are
per-run settings; [`derive_recipe.py`](derive_recipe.py) derives a run's recipe from a
partner run by these rules and changes nothing else:

| Setting | Rule |
| --- | --- |
| Heads | width / value head width (64); key/value heads equal query heads |
| SwiGLU width | 18/7 × width, rounded to a multiple of 64 |
| 1× Chinchilla | 20 prediction tokens per parameter of the normalized-softmax model (64-wide heads) at that depth and width, held for every variant at the shape |
| Batch | a shape change scales the tokens per update (524,288 at the reference) by 2^k, with k the nearest integer to log2(the shape's 1× parameters / 198,440,146), which holds the update count to within that rounding; a budget change keeps the partner's batch |
| Updates | budget × 1× tokens / tokens per update, rounded; the budget defaults to the partner's |
| Warmup | 455/7,570 of the updates (about 6.01%), rounded half up |
| Coefficient release | a partner's `optim.coefficient_release_step` and `coefficient_release_end_step` keep their fraction of the updates, rounded half up: 455 and 1,500 of 7,570 become 454 and 1,496 at the 12-layer shape, 1,138 and 3,750 at 2.5× |
| Validation | the reference's 9,961,472 validation tokens (4,864 sequences of 2,049), in whole training batches; cadence × budget |
| Learning rate | the partner's peak (0.001 unless a run sets another), floor 0.1 × peak; weight decay, betas and clipping unchanged |
| Initialization | the reference rules; a nonzero query-coefficient projection std keeps its multiple of 1/sqrt(width) |

| Shape | Layers × width | Heads | SwiGLU | 1× parameters | Batch | 1× updates | Warmup | `eval_batches` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 15 × 896 | 14 | 2,304 | 198,440,146 | 256 | 7,570 | 455 | 19 |
| 12-layer width 640 | 12 × 640 | 10 | 1,664 | 98,977,016 | 128 | 7,551 | 454 | 38 |

At the 12-layer shape the input and output embeddings are 41% of the parameters (29% at
the reference), so that step is 0.50× in total parameters but 0.41× without embeddings; with
half the tokens it is about 0.25× in training compute. Because validation runs in whole training batches, the rules reach shapes up to
batch 256 at context 2,048 (about 1.4× the reference's parameters); a larger shape needs
the validation batch decoupled from the training batch first. Derive and allocate a recipe
from the worktree root:

```bash
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.derive_recipe \
  --partner <run_id> --layers 12 --width 640 --output /tmp/<label>.yaml  # add --budget 2.5 for 2.5×
scaffolds/transformer/.venv/bin/python -m scaffolds.records create \
  --study experiments/transformer_pp --config /tmp/<label>.yaml --label <label>
```

A run at another budget is the data-scaled run at its shape: it keeps the partner's batch
and recomputes `optim.total_steps` (and so the cosine horizon) from its tokens, 18,925 at
2.5× for the reference and 18,878 for the 12-layer shape; `optim.warmup_steps` and the
validation cadence (`train.eval_early_every`, `train.eval_early_until`, `train.eval_every`)
scale with it. Peak and floor learning rate, weight decay, batch, data order, seed, and
checkpoint interval stay the same.
Every pretraining run reads the same sequence stream (data order 0) from its start, so a run
that reads fewer sequences sees a prefix of a longer run's tokens; a continuation resumes the
stream at its parent's position. The 12.0B-token training set covers up to about 22,900 updates at
batch 256 (45,800 at 128) without repeating data. `runs.csv` records each run's shape,
batch, peak learning rate, and `training_steps`; compare runs at the same shape and
budget, or the same variant across shapes or budgets.

| Budget | Updates | Warmup | Validation | Prediction tokens |
| --- | ---: | ---: | --- | ---: |
| 1× Chinchilla (reference) | 7,570 | 455 | every 100 through 1,500, then every 500 | 3,968,860,160 |
| 2.5× Chinchilla | 18,925 | 1,138 | every 250 through 3,750, then every 1,250 | 9,922,150,400 |

The 2.5× runs repeat five 1× runs that use the canonical QK setup at the 2.5× budget.
All five are complete; the [token_budget topic](results/pretraining/scalings/token_budget/README.md)
compares them with their 1x partners. Each ran on one GPU:

| 2.5× run | Label | 1× partner |
| --- | --- | --- |
| `r8ccda981be2b` | `softmax-2.5x` | none with the canonical QK setup |
| `rfe12e5c36e94` | `exp-2.5x` | `r6a76e7fbde45` (`exp-head-scale`) |
| `r4f1682c1b54d` | `fixed-m4-2.5x` | `r816ab0fbe119` (`fixed-m4-head-scale`) |
| `raa81f92b6aaf` | `static-m4-2.5x` | `r4339a245820e` (`static-m4-head-scale`) |
| `reb9b5be4ff1b` | `query-m4-2.5x` | `r2b22f2ff6461` (`query-m4-head-scale`) |

They exclude the H100 PCIe node `mastiff`, whose throughput projects past 24 hours,
and the B200 node `shiba`. Each requests 24 hours on `standard,long`, except exp,
which requests 48 hours on `long` (its pilot projects about 23 hours):

```bash
sbatch --parsable --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --time=24:00:00 --exclude=mastiff,collie,samoyed,doodle,terrier,shiba --job-name=<run_id> \
  --output=experiments/transformer_pp/runs/<run_id>/training.log \
  --error=experiments/transformer_pp/runs/<run_id>/training.log \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
  experiments/transformer_pp/runs/<run_id>/config.yaml "$(git rev-parse HEAD)" 1 B300,H100
```

Each record's `submission` holds its exact command and partition.

Five further 2.5× runs extend the comparison to key–query attention and to degree 8.
Home cluster: **ORCD**, with ORCD's byte-identical FineWeb manifests
(`/home/rafah/projects/ofm/datasets/fineweb_12b/`). They ran from launch commit
`8ef54e8`, one H100 each; retained checkpoints and logs are under ORCD's artifact root at
the paths recorded in each run. Degree-8 fixed Taylor, static,
and query use the Mosaic kernels; key–query uses the fused query–key kernel with the
same 32-by-32 backward tiles at degrees 4 and 8 as its 1× partners, and its GPU
acceptance runs the head-scale query–key backend tests.

| 2.5× run | Label | Source recipe | 1× partner |
| --- | --- | --- | --- |
| `r751984d1ca00` | `query_key-m4-2.5x` | `r501f5cca0d4c` (`query_key-m4-head-scale`) at the 2.5× schedule | `r501f5cca0d4c` |
| `r0ea4c732c5ac` | `fixed-m8-2.5x` | `r4f1682c1b54d` with `attention_degree: 8` | none with the canonical QK setup |
| `r6c9bcd661078` | `static-m8-2.5x` | `raa81f92b6aaf` with `attention_degree: 8` | none with the canonical QK setup |
| `r77bca86ef253` | `query-m8-2.5x` | `reb9b5be4ff1b` with `attention_degree: 8` | none with the canonical QK setup |
| `rb7e83a4b653f` | `query_key-m8-2.5x` | `r536dee0929d5` (`query_key-m8-head-scale`) at the 2.5× schedule | `r536dee0929d5` |

From the worktree root on ORCD, after committing the frozen inputs:

```bash
for run in r751984d1ca00 r0ea4c732c5ac r6c9bcd661078 r77bca86ef253 rb7e83a4b653f; do
  sbatch --parsable --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
    --gres=gpu:h100:1 --exclude=node3009,node3209,node1708,node1709,node4508,node2801,node3409 \
    scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
done
```

Regenerate the reference image from the current recipe with:

```bash
scaffolds/transformer/.venv/bin/python experiments/transformer_pp/plot_recipe.py
```

## Model scale

The [shape-pair collection](results/pretraining/scalings/l12_d640/shape_pairs/README.md) repeats eight attention
variants at the 12-layer width-640 shape. Each recipe is its reference-shape partner's,
derived by `derive_recipe.py --layers 12 --width 640` and allocated with
`scaffolds.records create`:

| Run | Label | Partner | Backend |
| --- | --- | --- | --- |
| `rf81c96f76a1d` | softmax-l12-d640 | `r9040f12f3d80` | cuDNN |
| `r3e2fa2532c23` | exp-l12-d640 | `r6a76e7fbde45` | fused |
| `r2c432bd3a2a4` | fixed-m4-l12-d640 | `r816ab0fbe119` | Mosaic |
| `r94e0f2b8cff9` | static-m4-l12-d640 | `r4339a245820e` | Mosaic |
| `r4cce9a985a70` | query-m4-w-decay-l12-d640 | `rca97cc9db8f2` | Mosaic |
| `r3d14b598d88f` | query-m4-forget-gate-no-rope-w-decay-l12-d640 | `r4a80e28ce0a7` | blocked |
| `ra5dfd978d3bd` | exp-forget-gate-no-rope-l12-d640 | `r183f08346ddc` | blocked |
| `r95a5691d293f` | query-m8-w-decay-l12-d640 | `r25fffc16c2f3` | Mosaic |

Home cluster: **Kennel**. All eight are complete; each record holds its launch commit.
After committing the inputs, submit each on one B300 or H100, choosing the partition
(`standard` or `long`) from the live allowance:

```bash
for run in rf81c96f76a1d r3e2fa2532c23 r2c432bd3a2a4 r94e0f2b8cff9 r4cce9a985a70 r3d14b598d88f ra5dfd978d3bd r95a5691d293f; do
  sbatch --parsable --partition=<standard|long> --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
```

Each record's `submission` holds its exact submission, and its `attempts` the partition and
node of every allocation.

## Degree scaling

The [degree scaling collection](results/pretraining/polynomial/degree_scaling/README.md) plots 1× terminal validation
perplexity against polynomial degree `m = 1-8` and 12 for four coefficient families of
unnormalized polynomial attention with per-head output RMSNorm and the canonical QK
setup: fixed Taylor (`c_r = 1/r!`), fixed Hermite (`exp(1/2) sum_r He_r(s)/r!` in
monomial form, the attention_scaling study's coefficients), learned static coefficients,
and tanh query coefficients with weight decay 0.1 on the projection W. Each new recipe
copies its family's `m = 4` run (Hermite copies fixed Taylor) and changes only the
degree and, for Hermite, the fixed coefficients. Four cells reuse completed runs. The
`m = 5` recipes copy their family's `m = 3` recipe in the same way, and the `m = 6` recipes
their family's `m = 5` recipe.

| Family | m = 1 | m = 2 | m = 3 | m = 4 | m = 5 | m = 6 | m = 7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed Taylor | `ra7f2fda1c792` | `rdb1c706a5b85` | `r81fad1755b11` | `r816ab0fbe119` (existing) | `r8a526282ac43` | `r167091e2aeac` | `re12e78d1ded3` |
| Fixed Hermite | `rddf0b0173f42` | `rdf6363a4b83c` | `rf378c0e67607` | `rbd0cd771c676` | `rf1993c745e17` | `r3a332ae60437` | `r751e8aaecb78` |
| Learned static | `r5c691128699f` | `r99c3ab7d8a77` | `r1f880c4ee659` | `r4339a245820e` (existing) | `r3feaf71ff7af` | `r5e6f23bd0533` | `r99ba8f9d26fc` |
| Query, W decay | `rf9099d70ab3a` | `rd6b4d16d81bb` (existing) | `r00f1f91a7803` | `rca97cc9db8f2` (existing) | `r5de86f9f02da` | `r688344e6dcc6` | `rdb67453630c8` |

Hermite at `m = 1` is `exp(1/2)` times Taylor at `m = 1`. The per-head output RMSNorm
removes that factor, so the two runs train the same function up to the norm's epsilon
and floating point.

Home clusters: the four new `m = 1` runs are Kennel's, from branch
`claude/degree-scaling-1x-kennel`; the other eight are ORCD's, from branch
`claude/degree-scaling-1x-orcd`. Both branches launch from the same commit. The four
`m = 5` runs are ORCD's, from branch `claude/degree-scaling-m5-orcd`, and the four `m = 6`
runs from `claude/degree-scaling-m6-orcd`, branched from `ba8494e7` so that they run the
same scaffold code as the other ORCD cells. The four `m = 7` runs, which copy their family's
`m = 6` recipe, come from `claude/degree-scaling-m7-orcd`, branched from `c3e963a6` for the
same reason. All of them launch the same way with their own run IDs. On ORCD, one H100 each, from the worktree root:

```bash
for run in rdb1c706a5b85 r81fad1755b11 rdf6363a4b83c rf378c0e67607 rbd0cd771c676 r99c3ab7d8a77 r1f880c4ee659 r00f1f91a7803; do
  sbatch --parsable --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
    --gres=gpu:h100:1 --exclude=node3009,node3209,node2900,node1708,node1709,node4508,node2801,node3409 \
    scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
done
```

On Kennel, one GPU each on `standard,long`. Taylor and Hermite at `m = 1` request the
same GPU type (`GPU=b300` or `GPU=h100`, with `GPU_TYPE` B300 or H100):

```bash
for RUN in ra7f2fda1c792 rddf0b0173f42 r5c691128699f rf9099d70ab3a; do
  sbatch --parsable --partition=standard,long --gres=gpu:$GPU:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=mastiff --job-name=$RUN \
    --output=experiments/transformer_pp/runs/$RUN/training.log \
    --error=experiments/transformer_pp/runs/$RUN/training.log \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    experiments/transformer_pp/runs/$RUN/config.yaml "$(git rev-parse HEAD)" 1 $GPU_TYPE
done
```

At `m = 8`, fixed Taylor `ra7ee8a4b2544` and fixed Hermite `ra040de24096c` copy their
family's `m = 6` recipe with degree 8 (and, for Hermite, the degree-8 coefficients). They
are Kennel's, from branch `claude/degree-scaling-m8`. Two cells reuse runs with the
`m = 6` recipe at degree 8: query is the key-width run `r25fffc16c2f3`
(`query-m8-dk64-w-decay`), and static is `r9c69dd7cfc8d` (`static-m8-head-scale`, branch
`codex/static-m8-1x`). On Kennel, one H100 each, excluding `akita`:

```bash
for RUN in ra7ee8a4b2544 ra040de24096c; do
  sbatch --parsable --partition=standard,long --gres=gpu:h100:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=akita,collie,samoyed,doodle,terrier,shiba --job-name=$RUN \
    --output=experiments/transformer_pp/runs/$RUN/training.log \
    --error=experiments/transformer_pp/runs/$RUN/training.log \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    experiments/transformer_pp/runs/$RUN/config.yaml "$(git rev-parse HEAD)" 1 H100
done
```

At `m = 12`, fixed Hermite `rdb9cd149d1ba` and learned static `r8d0354aec3c8` copy their family's `m = 8` recipe
(`ra040de24096c`, `r9c69dd7cfc8d`) with degree 12 (and, for Hermite, the degree-12 coefficients), evaluating head
RMSNorm with the max-abs prescale. They are Kennel's and the collection's Hermite and static cells at `m = 12`.
On Kennel, one GPU each on `long`:

```bash
for RUN in rdb9cd149d1ba r8d0354aec3c8; do
  sbatch --parsable --partition=long --time=24:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=collie,samoyed,doodle,terrier,dogo,mastiff --nice=1000 \
    --export=ALL,TRANSFORMER_STALL_MINUTES=60 --job-name=$RUN \
    --output=experiments/transformer_pp/runs/$RUN/training.log \
    --error=experiments/transformer_pp/runs/$RUN/training.log \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    experiments/transformer_pp/runs/$RUN/config.yaml "$(git rev-parse HEAD)" 1 B300,B200,H100
done
```

## Query coefficients across key width and degree

The [query_width_degree topic](results/pretraining/polynomial/dk_scaling/query_width_degree/README.md) trains
`query-m4-w-decay`'s recipe at `d_K = 8, 16, 32, 64` and `m = 2, 4, 8`, reusing
`rca97cc9db8f2` for `d_K = 64`, `m = 4`; the `m = 12` column (`r1b1123bf96e0`, `rcdfee1e67fd4`, `r4f3aa6be7108`, `r0fceea0627c8`) uses
the same command. Each new run takes one B300 or H100 on `standard,long`:

```bash
for RUN in r7bede0f75198 r1c80ab3a466b r16b23893884d rc90fb11d4772 rb5fe0aef572a rd10c2ebe1181 r18d67098c780 rcb1f56f31981 rf5b51bd384bc rd6b4d16d81bb r25fffc16c2f3; do
  sbatch --parsable --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=mastiff,collie,samoyed,doodle,terrier,shiba --job-name=$RUN \
    --output=experiments/transformer_pp/runs/$RUN/training.log \
    --error=experiments/transformer_pp/runs/$RUN/training.log \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    experiments/transformer_pp/runs/$RUN/config.yaml "$(git rev-parse HEAD)" 1 B300,H100
done
```

## Extrapolation ablation

The [extrapolation_ablation diagnostic](results/diagnostics/length_extrapolation/extrapolation_ablation/README.md)
evaluates 2,048-token checkpoints on 608 long documents at 16,384 tokens. One GPU each, no
training: `r313eb59e1d5f` scores exp, query + W decay and FoX with `evaluate_per_position.sbatch`;
`ra9834409e40a` rescores the query + W decay checkpoint with a 2,048-key window and with RoPE
distances clamped at 2,047, with `evaluate_extrapolation_ablation.sbatch`; and `r6122f26085ec`
measures per-key weights with `attention_position_weights.sbatch`. The ablation's launch:

```bash
sbatch --parsable --partition=standard,long --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=04:00:00 \
  --exclude=collie,samoyed,doodle,terrier,shiba --job-name=ra9834409e40a \
  --output=experiments/transformer_pp/runs/ra9834409e40a/training.log \
  --error=experiments/transformer_pp/runs/ra9834409e40a/training.log \
  experiments/transformer_pp/evaluate_extrapolation_ablation.sbatch \
  "$PWD" "$(git rev-parse HEAD)" ra9834409e40a
```

The other two use the same resources and arguments with their own scripts and run IDs.

## Diagnostic notes

### Noise

A second seed and data order shifted fixed Taylor and static m = 8 by 0.6–0.7% in
validation perplexity, but static's gap to fixed Taylor barely moved (+0.45% against
+0.35%; earlier QK setup). Compare variants within one seed only.

### Miscellaneous

At m = 4 on the earlier QK setup:

- The 10B learning rate, 3e-4, was 6.5–8.5% worse than 1e-3.
- Query tied fixed Taylor with cosine per-head QK normalization; with per-layer RMSNorm
  it trailed by 0.5%.

Per-degree score shifts `(s + beta_r)^r` on query m = 8 with RoPE and W decay, at the 12-layer
width-640 shape: query-dependent shifts were 3.55% worse, with more gradient spikes; static shifts tied
([score_biases](results/pretraining/scalings/l12_d640/score_biases/README.md)).

## Further experiments

### Even polynomial powers

The [even-powers topic](results/pretraining/other/even_powers/README.md) tests static
and query-conditioned coefficients using only orders 0, 2, 4, 6, and 8 at the
1× Chinchilla budget (7,570 updates). Both families compare with full degrees
four and eight. The full degree-eight static control `r9c69dd7cfc8d` is complete;
it matches the even-only static recipe `r45831d718944` with
`attention_coefficient_orders: null`, learning all nine coefficients from scratch.
These runs are hosted on Kennel. The topic records the explicit controls and
findings.

Launch the full static control from `worktrees/static-m8-1x`, branch
`codex/static-m8-1x`, after committing its recipe and syncing both locked CUDA
environments. It uses one H100 GPU with the same global batch of 256,
2,048-token context, seed 42, and `transformer_truncated_reference` initialization:

```bash
sbatch --parsable --partition=standard --gres=gpu:h100:1 --cpus-per-task=16 --mem=128G \
  --time=24:00:00 --exclude=akita,collie,samoyed,doodle,terrier,shiba \
  --job-name=r9c69dd7cfc8d \
  --output=experiments/transformer_pp/runs/r9c69dd7cfc8d/training.log \
  --error=experiments/transformer_pp/runs/r9c69dd7cfc8d/training.log \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
  experiments/transformer_pp/runs/r9c69dd7cfc8d/config.yaml af919f3f4af1a3e647d267cf098d385bbb952941 1 H100
```

The intercept-and-odd query run `r0bdac8e1b97b` (orders 0, 1, 3, 5 and 7, query + weight
decay at degree seven) is hosted on ORCD and trained on one H200. It ends at 16.054
terminal PPL, 9.8% above the even-only query run; the topic reports the comparison.
It launched from `worktrees/odd_powers`, branch `claude/odd-powers-orcd`, after
committing its recipe:

```bash
RUN=r0bdac8e1b97b
sbatch --parsable --job-name="$RUN" --output="experiments/transformer_pp/runs/$RUN/training.log" \
  --gres=gpu:h200:1 \
  scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.acceptance \
  "experiments/transformer_pp/runs/$RUN/config.yaml" "$(git rev-parse HEAD)" 1 H200
```

Once a run has started training, its `config.json` records the source commit, so a
resubmission passes that original launch commit (`0c9eed33` here) rather than `HEAD`.

### Per-order coefficient gates

The [order-gates topic](results/pretraining/other/order_gates/README.md) asks whether
multiplicative gates on individual polynomial orders improve query-conditioned attention
without a distance-dependent forget gate. Two runs add independent per-order sigmoid gates
(`model.attention_coefficient_gate: sigmoid`) to the query + weight decay, RoPE recipe of
`r25fffc16c2f3`: `r77698776d82c` at degree 8 and `r8c4a6ecdf4d2` at degree 10, both
hosted on ORCD (H200). Both end 7–8% worse than the ungated control; the topic records
the formulas, the control, the per-order gate findings and the exact launch commands.

`r1a5d217f030d` (`query-m4-w-decay-order-gdn-gates`, planned) copies the degree-four
query + weight decay, RoPE recipe of `rca97cc9db8f2` with only
`model.attention_coefficient_gate: gdn`: each layer, head and order multiplies its
coefficient by `alpha_r(x_t) = exp(-exp(A_log_r) softplus(w_r^T x_t + dt_bias_r))`, the
per-order query-distance gate of `r507193d47450` without its distance exponent. Every order
starts as a copy of one Gated DeltaNet draw per layer and head, so the per-head output
RMSNorm cancels the shared start up to its epsilon. The topic records the model, the
initialization, and the 2×2 with the distance-gate runs.

Home cluster: Kennel. Branch `claude/per-order-no-distance`, worktree
`worktrees/per-order-no-distance`; sync both locked CUDA environments as in
[CLUSTERS.md](../../CLUSTERS.md). The adapter
([coefficient_gdn_gate_acceptance.py](coefficient_gdn_gate_acceptance.py)) pins
`rca97cc9db8f2`'s recipe by SHA256 and rejects any scientific difference except the gate.
At initialization it requires every other parameter to equal the control's start (state
hash), each gate array to be one draw repeated over the orders, and the initial logits to
match the ungated recipe's within the RMSNorm epsilon bound (and to FP32 rounding with the
epsilon removed). It then runs the gate's CPU tests, its GPU qualification at degree 4
(the gated generator through Mosaic against FP64 at 2,048 tokens, and the gated BF16 Mosaic
model against the FP32 blocked model), and the shared pilot and fresh-process resume. The
control trained in about five hours on one H100. After committing the frozen inputs and
checking the live allowances, submit from the worktree root:

```bash
run=r1a5d217f030d
sbatch --parsable --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.coefficient_gdn_gate_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
```

The record captures the submission command and job ID. Resumptions keep the run ID,
recipe, launch commit and checkpoint.

### Query coefficient optimization

Two degree-four query/tanh runs test weight decay on the projection and a higher
learning rate on the coefficient offsets and amplitudes, separately. Both copy
`query-m4-head-scale` (`r2b22f2ff6461`) at the 1x Chinchilla budget and keep
factorial scaling on the entire coefficient. Their methods, explicit control,
and findings belong to the [query optimization topic](results/pretraining/polynomial/coefficient_optimization/query_optimization/README.md).
Their home cluster is Kennel; each uses one GPU with no dependency on the other.
Both runs are complete.

| Run | Label | Change from the control |
| --- | --- | --- |
| `rca97cc9db8f2` | `query-m4-w-decay` | Weight decay 0.1 on query projection W only |
| `rb74fa2ebede6` | `query-m4-ab-lr-3x` | 3x learning rate on a,b only; W retains its base LR and no decay |

From their isolated worktree, with both recipes and the implementation committed,
submit each independently after checking the live standard/long allowances:

```bash
for run in rca97cc9db8f2 rb74fa2ebede6; do
  sbatch --parsable --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
```

Each record captures its submission command and job ID. Resumptions keep the same
run ID, recipe, launch commit, and checkpoint; do not submit a duplicate live job.

### Projection decay at 2.5×

Four 2.5× runs repeat the completed query and key–query runs at degrees 4 and 8 with
weight decay 0.1 on the coefficient projections W
(`model.attention_coefficient_kernel_weight_decay: true`; for key–query, both the query
W and the key W_k). Each recipe is otherwise its control's; the query m = 4 recipe takes
ORCD's FineWeb manifests. The question, controls, and findings belong to the
[query optimization topic](results/pretraining/polynomial/coefficient_optimization/query_optimization/README.md#projection-decay-at-25).
Home cluster: **ORCD**. All four are complete: they ran from launch commit `7662886`,
one H100 each, and their retained checkpoints and logs are under ORCD's artifact root
at the paths recorded in each run. Key–query keeps its controls' fused query–key kernel
(`records create --allow-triton-attention`).

| Run | Label | Recipe |
| --- | --- | --- |
| `r77b617af91db` | `query-m4-w-decay-2.5x` | `reb9b5be4ff1b` with ORCD data paths |
| `ra15cbb16beb7` | `query-m8-w-decay-2.5x` | `r77bca86ef253` |
| `rb6313357059e` | `query_key-m4-w-decay-2.5x` | `r751984d1ca00` |
| `r5bd803b3e562` | `query_key-m8-w-decay-2.5x` | `rb7e83a4b653f` |

From the worktree root on ORCD, after committing the frozen inputs:

```bash
for run in r77b617af91db rb6313357059e ra15cbb16beb7 r5bd803b3e562; do
  sbatch --parsable --job-name="$run" --output="experiments/transformer_200m_4b/runs/$run/training.log" \
    --gres=gpu:h100:1 --exclude=node3009,node3209,node2900,node1708,node1709,node4508,node2801,node3409 \
    scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_200m_4b.acceptance \
    "experiments/transformer_200m_4b/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
done
```

### Coefficient fitting

The [coefficient fitting topic](results/diagnostics/overfitting/coefficient_oracle/README.md)
measures how far coefficients alone can fit a fixed batch of 256 or 1,024 sequences
with the pretrained backbone frozen: free coefficients, the trained query and
query-key generators, and static coefficients, all on degree-four backbones with
per-head QK scaling. Fitting metrics enter no canonical pretraining comparison.

Allocate a fit in its own worktree, commit the frozen inputs, then submit one B300 or
H100 job. For example, the query-generator fit on 256 sequences:

```bash
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_coefficient_fit prepare \
  --parent /data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r2b22f2ff6461 \
  --sequence-count 256
# Commit the allocated recipe before submitting; resumptions keep its run ID.
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_coefficient_fit submit \
  <run_id> --partition standard --time-limit 24:00:00
```

The shared fitting runtime qualifies the frozen-backbone update and checkpoint
resume before production. The launcher checks frozen inputs at each start and
requeue and selects the locked CUDA environment for its GPU.

#### Static and generator fits on the Taylor backbone

The topic's fits use their own families' backbones. These two share the fixed Taylor backbone `r816ab0fbe119` with
the free table `rda6029c3286f`, on the same 256 sequences:

| Run | Fit | Start |
| --- | --- | --- |
| `rc4a01e9b78d7` | Static `[layer, head, order]` table | Taylor's exact `1/r!` |
| `r1eef696f4e4a` | Query generator of `r2b22f2ff6461`'s recipe, attached to the backbone | Its own initialization, amplitude zero: the Taylor model |

Neither joins the coefficient-fitting selection (`--no-register`); the results are in
[taylor_backbone_fits](results/diagnostics/overfitting/taylor_backbone_fits/README.md).

```bash
P=experiments/transformer_pp/runs
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_coefficient_fit prepare \
  --parent $P/r816ab0fbe119 --parameterization static_coefficients --sequence-count 256 --no-register
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_coefficient_fit prepare \
  --parent $P/r816ab0fbe119 --generator-from $P/r2b22f2ff6461 --sequence-count 256 --no-register
# Commit the frozen inputs, then submit behind codex's runs, without JAX_PLATFORMS in the environment (sbatch exports it):
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_coefficient_fit submit rc4a01e9b78d7 \
  --partition long --time-limit 04:00:00 --nice 1000
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_coefficient_fit submit r1eef696f4e4a \
  --gpu-type B300 --partition long --time-limit 06:00:00 --nice 1000
```

## Learned weight captures

[Learned polynomials](results/diagnostics/learning_dynamics/learned_polynomials/README.md)
reads `r5d15ce761c96`, a forward-only capture (`diagnose_learned_weights.py`) of every
layer's queries, keys and weight coefficients on the first fitting sequence. It covers
ten trained runs at their validation-best checkpoints and the static (`rceea84f19f6b`)
and free (`rda6029c3286f`) fits, each replayed on its frozen parent; the page leaves the fits out.
`r0a61af7a5cbf` adds the static degree-4 model (`r4339a245820e`) on an A6000: its recipe's
`attention_backend: blocked` runs the reference backend, the same function, where Mosaic cannot. A wrapper around the
attention core records the weight `w(s) = f(s) sum_r c_r phi(s)^r` that each call applies.
Every model passes two checks:

- The core's output, recomputed in FP32 from the captured operands, matches the kernel's
  own: median row error at most 0.01 after each row is scaled to unit RMS.
- Its NLL replays within 0.002: a trained run's recorded validation NLL, or a fit's
  recorded per-sequence NLL.

The best-polynomial model's transformed Mosaic kernel runs only on H100 and B200, so the
capture runs on one H100. Submit a registered capture from its worktree after committing
its recipe:

```bash
study=experiments/transformer_pp
sbatch --partition=debug --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G --time=01:00:00 \
  --output="$study/runs/${run_id:?registered run ID}/training.log" \
  "$study/diagnose_learned_weights.sbatch" "$PWD" "$(git rev-parse HEAD)" "$run_id"
```

## Matched Taylor continuations

Continuations start from a pretrained checkpoint and train a fixed number of further
updates with the shared trainer and acceptance procedure. They preserve the backbone
optimizer and the next training-data position, with a fresh Adam clock for newly
introduced coefficients. The launcher defaults to six hours, including the shared
acceptance procedure's two-hour reserve. Each job requests one B300 or H100 GPU; the
launcher's frozen-source check and shared runtime qualification run on every allocation,
and the scientific global batch stays fixed through gradient accumulation.

The [learned-coefficient topic](results/diagnostics/continued_pretraining/learned_coefficient_continuation/README.md)
introduces degree-four static or query coefficients (the latter with a decayed projection
`W`) after 7,500 updates of fixed-Taylor or unnormalized-exp pretraining, 2,000 updates each
with the canonical QK norm. The Taylor-parent branches reuse the fixed-Taylor control
`r82203a85ef8e`; the exp-parent branches switch to the degree-four Mosaic kernel and have no
control of their own. Prepare in one worktree, then commit frozen inputs before submission:

```bash
PREPARE="scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation prepare --topic learned_coefficient_continuation"
TAYLOR=/data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r816ab0fbe119
EXP=/data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r6a76e7fbde45
JAX_PLATFORMS=cpu $PREPARE --conditioning static --parent $TAYLOR --control r82203a85ef8e
JAX_PLATFORMS=cpu $PREPARE --conditioning query --kernel-weight-decay --parent $TAYLOR --control r82203a85ef8e
JAX_PLATFORMS=cpu $PREPARE --conditioning static --parent $EXP --control none --degree 4
JAX_PLATFORMS=cpu $PREPARE --conditioning query --kernel-weight-decay --parent $EXP --control none --degree 4
JAX_PLATFORMS=cpu $PREPARE --conditioning static --parent $EXP --control-only --degree 4
# Already allocated below; reuse these IDs for resumptions.
for RUN in r2e081e09c19a rae91f24b06b4 r7e6a68545d4f r673e14eab803 rddcbe6dfb1eb; do
  scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation submit \
    $RUN --topic learned_coefficient_continuation --partition standard,long --time-limit 10:00:00
done
```

The [per-token query scale topic](results/diagnostics/continued_pretraining/token_query_scale_continuation/README.md)
compares a bounded per-token score scale on Q, `exp(gamma_h + a_h cos(w_h, x_t))`, with a
matched fixed-Taylor continuation of the canonical head-scaled parent. Both train all
backbone parameters for 2,000 additional updates; the gate starts closed (`a_h = 0`) and
its parameters use their own constant learning rate of 0.001. The query-temperature
run `re563830cf150` applies weight decay 0.1 to its direction `w` and leaves the
amplitude exempt; `r82203a85ef8e` is the fixed-Taylor control. Reproduction commands
are in [CPT with projection weight decay](#cpt-with-projection-weight-decay).

The [forget-gate continuation topic](results/diagnostics/continued_pretraining/forget_gate_continuation/README.md)
is a positive control for the protocol: it adds the pretraining winner's attention (tanh
query coefficients at zero amplitude plus Gated DeltaNet's forget gate at its standard
open initialization, on the blocked backend) to the same parent, reusing the completed
fixed-Taylor control above. Prepare with `--control`, then commit frozen inputs before
submission; the blocked backend trains at about 6 s per update on a B300 and slower on an
H100, so the allocation is a day:

```bash
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation prepare \
  --conditioning forget_gate --control r82203a85ef8e \
  --parent /data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r816ab0fbe119
# Already allocated below; reuse this ID for resumptions.
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation submit \
  rd5ea49c1fde6 --conditioning forget_gate --partition long --time-limit 48:00:00
```

On an H100 PCIe the blocked backend trains this recipe at 16.7 s per update (about 10 h
for the budget), and the pilot's slowest-step projection reached 31 h, beyond `standard`'s
24 h limit; the `long` allocation only clears that projection.

### Continuing pretrained static and query models

The [learned-coefficient CPT comparison](results/diagnostics/continued_pretraining/learned_coefficient_continuation/README.md#continuation-of-the-pretrained-learned-models)
also continues static and query + W decay models from their own step-7,500
checkpoints for 2,000 updates. All existing parameters and Adam history are retained,
at a constant learning rate of 0.0001. Their coefficients have already been trained,
so the separate 0.001 rate for newly introduced coefficients does not apply.
Home cluster: Kennel. Prepare both in an isolated worktree and commit before launching:

```bash
PARENTS=/data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation prepare \
  --parent "$PARENTS/r4339a245820e" --conditioning static --preserve-all-parameters --topic learned_coefficient_continuation
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation prepare \
  --parent "$PARENTS/rca97cc9db8f2" --conditioning query --preserve-all-parameters --topic learned_coefficient_continuation
# Existing executions; do not allocate replacements for resumptions.
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation submit \
  r1522cd56901a --topic learned_coefficient_continuation --partition standard --time-limit 10:00:00
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation submit \
  rdfc42659424f --topic learned_coefficient_continuation --partition long --time-limit 10:00:00
```

Partitions follow the live standard/long allowances; these independent jobs each
request one H100 or B300 and complete full acceptance before production training.

### CPT with projection weight decay

Two additional continuations reuse Taylor parent `r816ab0fbe119` at update 7,500 and
fixed-Taylor control `r82203a85ef8e`. Both train all parameters for 2,000 more updates
with the same data order and constant learning rates: 0.0001 for the backbone and
0.001 for introduced parameters. FoX **without RoPE**, `r554ce7da6a8a`, applies decay
0.1 to the coefficient projection `W` and forget-gate projection `w_alpha`; their
amplitudes and biases remain exempt. Query-temperature **with RoPE**, `re563830cf150`,
applies decay 0.1 to its direction `w` only, leaving its amplitude exempt. Definitions,
controls, and findings belong to the [forget-gate topic](results/diagnostics/continued_pretraining/forget_gate_continuation/README.md)
and [query-temperature topic](results/diagnostics/continued_pretraining/token_query_scale_continuation/README.md).

Prepare fresh reproductions in an isolated worktree; the commands below allocate new IDs:

```bash
PARENT=/data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r816ab0fbe119
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation prepare \
  --parent "$PARENT" --conditioning forget_gate --control r82203a85ef8e --no-rope --kernel-weight-decay
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation prepare \
  --parent "$PARENT" --conditioning token_scale --control r82203a85ef8e --token-scale-kernel-weight-decay
```

The two recorded runs are complete. For a fresh reproduction, substitute the new
allocated IDs below after committing frozen inputs. Submit independently; these limits
include GPU acceptance. Check live allowances before reproducing:

```bash
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation submit \
  r554ce7da6a8a --conditioning forget_gate --partition standard --time-limit 24:00:00
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_continuation submit \
  re563830cf150 --conditioning token_scale --partition standard --time-limit 10:00:00
```

Each allocation qualifies the actual configuration, parameter decay policy, checkpoint
restoration, finite training pilot, and fresh-process resume before production begins.

### Forks of the exponential at its terminal update

Requested on ORCD on 2026-11-27: does a trained exponential model gain from switching to a Taylor-initialized query
polynomial when both branches get the same next 4B tokens? Two runs fork the completed exponential run `r19dfa87cb7ed`
(the 15-layer width-896 shape, `d_K = d_V = 64`, seed 42, peak rate 2e-3; [two and four times the learning rate at key
width 64](#two-and-four-times-the-learning-rate-at-key-width-64)) at its terminal update, 7,570.
[Results](results/diagnostics/continued_pretraining/exp_query_fork/README.md).

| Run | Label | Branch | Attention |
| --- | --- | --- | --- |
| `rda011906861b` | `exp-lr-double-terminal-fork-exp` | exp -> exp | the parent's: unnormalized `exp(s)`, row-maximum shift, fused kernel |
| `r68f1cbfed2ef` | `exp-lr-double-terminal-fork-query-m8-w-decay` | exp -> query | `r90776a5d4175`'s: degree-8 tanh query coefficients on raw scores, W decay, Mosaic |

- **Parent state.** Only the parent's validation-best checkpoint (update 7,500) survived retention. The terminal state
  was rebuilt by replaying the parent's last 70 updates once from it, with the parent's launch commit (`db4b0a35`),
  recipe, optimizer state, schedule, data order and runtime environment on an ORCD H100 (job 30686778, node node2501),
  outside the parent's run and artifacts. The replay reproduced the recorded step-7,500 validation NLL exactly
  (2.6540640561204207), each logged train NLL of updates 7,510-7,570 within 4.4e-5 (the spread between batches is
  0.025), and the terminal validation within 2.4e-6 in NLL (perplexity 14.2150923 against the recorded 14.2151265). It
  is not bit-identical, and separate GPU executions of training are not bitwise reproducible, so the original terminal
  bits cannot be recovered. Of the 2,130 QK RMSNorm gains and head scales the parent recorded at update 7,570, 32
  differ by more than the 1e-4 set before the replay ran, at most 7.1e-4 (a layer-0 head scale). Over the 70 updates
  these parameters moved by a median of about 5e-4. The replay's movements correlate with the parent's at 0.9995 for
  the gains and 0.9925 for the head scales, and most of the larger differences are in layer 0. The rebuilt checkpoint
  is kept at
  `/orcd/pool/006/rafah/functional_memory/artifacts/experiments/transformer_pp/runs/r19dfa87cb7ed/reconstructed_checkpoints/7570`
  (tree SHA256 `59c7f06fb08eae083959bba7978293ff6d4acb1fb5ba4e41f58a2e9c8b965e94`), with the replay's log and
  comparison beside it in `7570-replay/`.
- **Fork.** Each child is a fork (`continuation.optimizer: fresh`; [scaffold](../../scaffolds/transformer/README.md#forks-the-parents-weights-with-a-fresh-optimizer)):
  the parent's weights with a fresh AdamW at update 0 on the parent's own schedule (455 warmup updates, peak 2e-3,
  cosine to 2e-4 over 7,570 updates), reading the parent's packed stream from sequence 1,937,920, the first after the
  parent's last update: 7,570 batches of 256 x 2,048 prediction tokens, 3,968,860,160 tokens per branch, the same in
  both. The exp child keeps every parameter (`preserve_all_parameters`). The query child takes every shared array from
  the parent (Q/K/V and output projections, QK RMSNorm gains and head scales, head RMSNorm gains, MLP, norms and
  embeddings) and starts its new coefficient arrays at `r90776a5d4175`'s own initial draw: bias 1 and amplitude 0
  under the factorial scales, so every query starts at `T_8(s) = sum_{r<=8} s^r / r!`. No SoS, softplus or prefactor;
  attention stays unnormalized with per-head RMSNorm. Every parameter trains, including the gains and the new
  coefficients, with one AdamW. Each child evaluates the parent's full validation set (19 x 256 sequences) before its
  first update, as its update-0 validation; the switch cost is the query child's update-0 perplexity minus the exp
  child's. Validation then follows the parent's cadence (every 100 updates to 1,500, then every 500, and the
  terminal update).
- **Recipe.** A child is its partner's recipe (`r19dfa87cb7ed` or `r90776a5d4175`) plus the pinned fork and
  `train.retain_terminal_checkpoint: true`, which keeps the terminal checkpoint, the full resumable state, beside the
  validation best for future continuation (the user's request; AGENTS.md otherwise keeps the best alone). At close-out
  both the validation-best and the terminal checkpoint move to the artifact root (`selected_checkpoint` and
  `terminal_checkpoint` in each record). `terminal_fork_acceptance.fork_recipe` derives the recipes, allocated with
  `scaffolds.records create`.
- **Acceptance.** The [adapter](terminal_fork_acceptance.py) refuses any other difference from the partner and pins
  the fork: the parent recipe, data identity, the rebuilt checkpoint's tree hash, the parent step and the data
  position. Its CPU initialization check restores the rebuilt checkpoint and requires every shared array to be the
  parent's bit for bit, and the query child's new arrays to be `r90776a5d4175`'s initial arrays. Its pilot check pins
  the batches the pilot records and reads, the parent's last (sequences 1,937,664-1,937,919) and the fork's first
  (1,937,920-1,938,175), which the trainer also checks its first update against in every execution that runs it. Both
  children train on one ORCD H100, the partners' GPU; each kernel qualifies at the launch commit through
  `validation/qualify_acceptance_orcd.sbatch` first.

Each kernel qualified on an ORCD H100 80GB HBM3 (driver 595.112.07) at the launch commit `798cf1b6`, through
`validation/qualify_acceptance_orcd.sbatch`: every test stage, the initialization check, a 20-update pilot from update
0 and its resume. The two qualifications shared node4109, so the pilots' rates are upper bounds.

| Run | Branch | Qualification job, node | Backend | Tests passed: CPU, distributed, GPU | Pilot, s/update | Projected run |
| --- | --- | --- | --- | --- | ---: | ---: |
| `rda011906861b` | exp -> exp | 30695067, node4109 | fused | 526, 10, 88 | 2.16 | 4.78 h |
| `r68f1cbfed2ef` | exp -> query | 30695068, node4109 | Mosaic | 632, 10, 76 | 3.36 | 7.32 h |

Submit from the study's worktree root at the qualification commit:

```sh
submit() {  # run, launch commit
  sbatch --parsable --job-name="$1" --output="experiments/transformer_pp/runs/$1/training.log" \
    --gres=gpu:h100:1 --exclude=node3009,node3209,node2900,node1708,node1709,node4508,node2801,node3409 \
    scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.terminal_fork_acceptance \
    "experiments/transformer_pp/runs/$1/config.yaml" "$2" 1 H100
}
for run in rda011906861b r68f1cbfed2ef; do submit "$run" 798cf1b6f989b60a47f2cd7b7c7bb8ce123a87fe; done
```

`mit_preemptable` preempted `rda011906861b` once and `r68f1cbfed2ef` twice before its first production update; each
requeue reused the passed acceptance stages. The third start of `r68f1cbfed2ef` (job 30704725, node2906, 2026-11-27
22:04) exited with status 18 at the launcher's GPU query, one second in, before any training step. That is `nvidia-smi`'s
status for a driver/library version mismatch; a probe of the node did not start in time to confirm it. Slurm does not
requeue a failed job, so the run was submitted again (job 30774057) with `node2906` added to the excluded nodes.

### Plain scaled dot-product attention at key width 64

Requested on ORCD on 2026-12-06: is QK normalization a good idea? Eight runs at the reference shape and 1x budget remove
it from four kernels, at the recipe's rate and at double: no RMSNorm on q and k, no learned Q/K channel gains and no
learned per-head score scale, so a score is `<RoPE(q), RoPE(k)> / sqrt(d_K)` (`model.qk_norm: false`,
`model.qk_norm_head_scale: false`, allocated with `--allow-plain-qk`). [Results](results/pretraining/polynomial/qk_norm/plain_qk/README.md).
On 2026-12-07 the user asked for two more: `e^s h_t(z)` again, on the overflow-safe row-power shifted kernel, and
static m = 8 with QK norm at double the rate. [Results](staging/plain_qk_followups/README.md).

| Kernel | 1x | 2x | QK-norm partner, 1x | QK-norm, 2x |
| --- | --- | --- | --- | --- |
| exp | `re79937fe4773` | `rb2291a64bd75` | `r6a76e7fbde45` (14.257) | `r19dfa87cb7ed` (14.212) |
| static m = 8 | `r31455b1aff9b` | `r5c251173cc80` | `r9c69dd7cfc8d` (14.294) | `rc6c874325e51` (14.573) |
| tanh query, m = 8, W decay | `r95245f5f58ce` | `rd177a4600b08` | `r25fffc16c2f3` (14.323) | `r90776a5d4175` (14.742) |
| `e^s h_t(z)`, core 8 | `rb5bb8108531a` | `re3780dce6dd6` | `raeaa47865867` (14.067) | `r39d0469cc122` (14.001) |
| `e^s h_t(z)`, core 8, row-power shift | `rd312f6714da3` | `ra3d7d55fd30d` | `raeaa47865867` (14.067) | `r39d0469cc122` (14.001) |

- **Recipe.** The 1x partner's recipe with the two QK switches off and its peak and floor rates times one or two;
  every other setting is the partner's (the row-power reruns also change the kernel, below), and every run takes the
  max-abs prescale (and exp the row-maximum shift), as every new run does. The unused QK fields keep the partner's
  values, as in `reeb92d46a95d`. `plain_qk_acceptance.recipe` derives the recipes; at double the rate each of the first
  four rows equals its QK-norm run but for the two switches.
- **Acceptance.** The [adapter](plain_qk_acceptance.py) refuses any other difference. Its initialization check requires
  every initial array of the partner's but the three QK-norm arrays (`qk_norm_q_gain`, `qk_norm_k_gain`,
  `qk_norm_head_log_scale`, 2,130 parameters), bit for bit; they draw no randomness. Plain scores start smaller than
  normalized ones. The runs train on one ORCD H100 each, where the partners' kernels are qualified, and each kernel
  qualifies at the launch commit through `validation/qualify_acceptance_orcd.sbatch` first.
- **Numerical risk.** On Mosaic, `e^s h_t(z)` computes its exp prefactor unshifted, so a score above about 65 makes its
  row NaN, a recorded numerical failure. QK normalization bounded the partners' scores (maxima of 14 to 32); nothing
  bounds them here. The polynomial kernels overflow only near `|s| ~ 1e4`, and the fused exp kernel is shifted. Both
  `e^s h_t(z)` runs failed this way during warmup, at updates 273 (1x) and 265 (2x).
- **Row-power reruns.** `rd312f6714da3` and `ra3d7d55fd30d` are `rb5bb8108531a` and `re3780dce6dd6` on the row-power
  shifted fused kernel (`model.attention_backend: fused`, `model.attention_polynomial_shift: row_power`): the same
  function, evaluated in units of each row's largest key bound `s + 8 log max(1, z)`, so finite at any score. Nothing
  else changes, and the Mosaic runs' failures stand as results of the unshifted kernel. The adapter's
  `exp_prefactor_softplus_sos_row_power` cell takes the same partner with those two settings, requires the fused
  backend, and trades the Mosaic suites for the shifted kernel's own cases and its width-64 cases
  (`tests/test_shifted_polynomial_key_width.py`), on the allocated GPU.
- **The shifted kernel at width 64.** It had trained at width 64 only on ORCD H200s without a prefactor, and
  `e^s h_t(z)` only at width 4 with QK norm, on Kennel's B200s and B300s. The width module now runs `e^s h_t(z)` at width 64
  against FP64, also at row maxima of 100 and 300 (where `e^s` overflows FP32), checks that every output and gradient
  stays finite at score scales to 2,000, and compares the plain-score model, fused against blocked. On an ORCD H100
  (job 32025924) these cases and the module's width-4 ones pass
  ([validation](../../scaffolds/transformer/validation/README.md#row-power-shifted-query-polynomials-2026-11-21)).
- **Static at double the rate.** `rc6c874325e51` is `r9c69dd7cfc8d` at twice its peak and floor rates, with the
  max-abs prescale and ORCD's manifest copies: `r5c251173cc80` with both QK switches on. The learning-rate adapter's
  `static_dk64` partner admits it, on ORCD's H100s, where the plain runs qualified the static Mosaic kernel; its
  initialization check requires the partner's arrays bit for bit.
- **Confounds.** The 1x partners trained on Kennel (exp and query on a B300, static and `e^s h_t(z)` on H100s) with
  the plain head-RMS arithmetic, and exp unshifted: the same functions. The row-power reruns compute their partners'
  function with other arithmetic (the shifted fused kernel, not Mosaic).

The launch commit is `8c421c83`. Each kernel qualifies at it first, on the run at double the rate. Submit from the
worktree root:

```sh
submit() {  # run, launch commit
  sbatch --parsable --job-name="$1" --output="experiments/transformer_pp/runs/$1/training.log" \
    --gres=gpu:h100:1 --exclude=node3009,node3209,node2900,node1708,node1709,node4508,node2801,node3409,node2906,node2435 \
    scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.plain_qk_acceptance \
    "experiments/transformer_pp/runs/$1/config.yaml" "$2" 1 H100
}
for run in re79937fe4773 rb2291a64bd75 r31455b1aff9b r5c251173cc80 r95245f5f58ce rd177a4600b08 rb5bb8108531a \
    re3780dce6dd6; do
  submit "$run" 8c421c835bf7617837d2d23205e5c85dabb79c80
done
```

The follow-ups' launch commit is `9b3720c2`. The row-power kernel qualified at it on the run at double the rate (job
32027329: every stage, with a pilot projecting 6.3 s per update). The static run's test stages passed in job
32027330, which preemption stopped in its pilot; its production acceptance runs the rest. With `submit` above for the
reruns:

```sh
for run in rd312f6714da3 ra3d7d55fd30d; do submit "$run" 9b3720c20da2cc78e4e407bc32596c393aabfca4; done
sbatch --parsable --job-name=rc6c874325e51 --output=experiments/transformer_pp/runs/rc6c874325e51/training.log \
  --gres=gpu:h100:1 --exclude=node3009,node3209,node2900,node1708,node1709,node4508,node2801,node3409,node2906,node2435 \
  scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.learning_rate_acceptance \
  experiments/transformer_pp/runs/rc6c874325e51/config.yaml 9b3720c20da2cc78e4e407bc32596c393aabfca4 1 H100
```

### Query-dependent temperature at key width 64

Requested on ORCD on 2026-12-07: does a query-dependent temperature help polynomial attention? Six runs at the reference
shape and 1x budget add QK RMSNorm's per-token query scale (`model.qk_norm_token_scale: cosine`) to six Mosaic kernels
at degree eight: after RMSNorm and its gains, and before RoPE, each query is multiplied by
`exp(gamma_h + a_h cos(w_h, x_t))`, with `x_t` the attention input, so every score in query t's row takes a per-token,
per-head temperature between `e^(gamma_h - |a_h|)` and `e^(gamma_h + |a_h|)`. The amplitude `a_h` starts at zero, so
each run starts at its control's model (below); AdamW decays the direction `w_h` alone
(`model.qk_norm_token_scale_kernel_weight_decay: true`). The Plan page's temperature sweep (Kennel) holds the head-scale
starts these runs build on. [Results](results/pretraining/polynomial/temperature/query_temperature/README.md).

| # | Run | Kernel, m = 8 | Rate | Initial head scale | Partner (best PPL) | Control without the token scale |
| ---: | --- | --- | --- | ---: | --- | --- |
| 1 | `r414a5cec9cef` | static `e^s h(z)`, `z = softplus(s)` | 2x | 1 | `r5373bdd75d07` (14.053) | the partner |
| 2 | `r863e2d890568` | tanh query `e^s h_t(z)`, W decay | 2x | 1 | `r39d0469cc122` (14.001) | the partner |
| 3 | `r22f47442a482` | static `h(z)` | 2x | 2 | `r5373bdd75d07` | Kennel's `r95e8d1e6374f` |
| 4 | `r429be5b94855` | tanh query `h_t(z)`, W decay | 2x | 2 | `r39d0469cc122` | Kennel's `r6de407844e3a` |
| 5 | `r79751bcd40fb` | static direct, raw scores | 1x | 1 | `r9c69dd7cfc8d` (14.294) | the partner |
| 6 | `rf9362e573e4f` | tanh query direct, W decay | 1x | 1 | `r25fffc16c2f3` (14.323) | the partner |

- **Recipe.** Each is its partner's recipe (`query_temperature_acceptance.recipe`) with the two token-scale settings,
  head RMSNorm's max-abs prescale (new for 5 and 6, the same function) and ORCD's copies of the dataset manifests; 3
  and 4 also drop the exp prefactor and start the head scales at 2 (`qk_norm_head_scale_initial: 2.0`, gamma_h = log 2).
  The partners of 1 to 4 trained at twice the recipe's rate (peak 0.002, floor 0.0002) and those of 5 and 6 at its rate
  (0.001, 0.0001), so every rate is the partner's. Every other setting is the partner's, gradient-event capture
  included (on for 1 to 4, off for 5 and 6). Runs 3 and 4 are also the core runs `r54f771e54722` (static `h(z)`, 14.354)
  and `r41a4c74c5f58` (query `h_t(z)`, 14.339) at twice their rate, with the head scales starting at 2, the token scale,
  the prescale and ORCD's manifests.
- **Acceptance.** The [adapter](query_temperature_acceptance.py) refuses any other difference. Its initialization check
  requires every initial array of the partner's, bit for bit, but the head log scales where 3 and 4 start them at
  log 2; the two token-scale arrays (`qk_norm_token_scale_kernel`, `w_h` drawn N(0, 1/896) from the mechanism stream,
  and `qk_norm_token_scale_amplitude`, zero: 188,370 parameters) at their declared starts; and the softmax backbone.
  The token scale multiplies q before any kernel, so Mosaic sees scaled queries; the CPU stage adds the token-scale
  suites. Each run trains on one ORCD Hopper GPU, an H100 or an H200, and its acceptance qualifies its kernels on its
  allocated GPU before its pilot and resume.
- **Numerical risk.** On Mosaic, `e^s h(z)` computes its exp prefactor unshifted, so a score above about 65 makes its row
  NaN, a recorded numerical failure. QK normalization kept the partners' validation scores at or below 21.9 (static)
  and 17.6 (query), but the token scale can raise a row's scores by up to `e^|a_h|`, and `a_h` is neither bounded nor
  decayed. This affects runs 1 and 2.
- **Confounds.** Partners 1, 5 and 6 trained on Kennel (a B200, an H100 PCIe and a B300) and partner 2 on an ORCD H100,
  with the plain head-RMS arithmetic for 5 and 6: the same functions. The controls of 3 and 4 (head scales starting at
  2, no token scale) trained on Kennel's B200s, on branches not yet on origin (`ag/temperature-sweep`,
  `ag/static-sos-sp-hs2`), so their recipes have not been compared with these runs'.

The launch commit is `ac106b46`. The runs go to H100s, which Slurm expected to free first: on 2026-12-07 its estimate
for a one-H100 job was a day, and for an H200 or a B200 more than three. Runs 5 and 6 queue behind 1 to 4 with
`--nice=1000` (about eight hours of queue age, so a run of 1 to 4 requeued within that time still starts first).
Submit from the worktree root:

```sh
submit() {  # run, launch commit, nice
  sbatch --parsable --nice="$3" --job-name="$1" --output="experiments/transformer_pp/runs/$1/training.log" \
    --gres=gpu:h100:1 \
    --exclude=node3009,node3209,node2900,node1708,node1709,node4508,node2801,node3409,node2906,node2435,node4109 \
    scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.query_temperature_acceptance \
    "experiments/transformer_pp/runs/$1/config.yaml" "$2" 1 H100,H200
}
for run in r414a5cec9cef r863e2d890568 r22f47442a482 r429be5b94855; do
  submit "$run" ac106b4665f71723039ffb5318c2a6bcd4e70d39 0
done
for run in r79751bcd40fb rf9362e573e4f; do
  submit "$run" ac106b4665f71723039ffb5318c2a6bcd4e70d39 1000
done
```

## Teacher-activation coefficient distillation

The open [coefficient-oracle topic](results/diagnostics/overfitting/coefficient_oracle/README.md#dense-distillation-from-the-free-teacher)
documents the scientific protocol and its two batches: the fitting batch, and one
fresh batch that scores the selected generator once. `rec777591a61b` distills the degree-four B256 free teacher into the
existing dense generator with a frozen Taylor backbone. Home cluster: **Kennel**.
Its source checkpoints remain in the primary checkout; all new outputs belong
to the run in its isolated worktree until completion.

From the experiment worktree, after syncing both locked CUDA environments:

```bash
# Already allocated as rec777591a61b; prepare is only for a fresh execution.
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_coefficient_distillation prepare \
  --teacher /data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/rda6029c3286f
# Commit the frozen execution set before submission.
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.launch_coefficient_distillation submit rec777591a61b
```

The launcher uses one available H100 or B300 on `standard`, with no scheduling
dependency, and runs full-size qualification before fitting. `--gpu-type h100`
or `--gpu-type b300` pins a GPU type if required. Requeues restore the latest
generator, Adam state, fixed data identities, and the lowest-regression-error
candidate. Completed runs retain that selected generator and refer to the unchanged
parent checkpoint for their frozen backbone.

## Query–key polynomial pretraining

Three full-budget pretraining runs use unnormalized learned polynomial attention
whose order-r coefficient depends on both the query and the key,
`c_r(x_t) [1 + a_key_r tanh(W_key_r x_i)]` with `c_r(x_t) = [b_r + a_r tanh(W_r x_t)] / r!`.
Offsets start at one and amplitudes at zero, so each run starts at fixed Taylor;
coefficient projections start from N(0, 1/896). Learned parameters are independent
per layer and head, the attention output uses per-head RMSNorm, and QK normalization
is the canonical setup with the learned per-head score scale. The degree-four fixed,
static, and query runs with the same QK setup are `r816ab0fbe119`, `r4339a245820e`,
and `r2b22f2ff6461`.

| Degree | Run |
| --- | --- |
| 4 | `r501f5cca0d4c` |
| 8 | `r536dee0929d5` |
| 12 | `r2459b843ca81` |

Home cluster: **ORCD**, with ORCD's byte-identical FineWeb manifests. Each ran on one
H100 80GB HBM3 with the fused query–key kernel (allocated with
`--allow-triton-attention`; 32-by-32 backward tiles at degrees 4, 8, and 12) at source
commit `bf99d0e` (branch `claude/transformer-200m-4b-query-key-head-scale-orcd`).
GPU acceptance ran the fused query–key head-scale backend tests at degrees 4, 8, and
12. Retained checkpoints and logs are under ORCD's artifact root,
`/orcd/pool/006/rafah/functional_memory/artifacts/`, at the paths recorded in each
run. The node exclusions skip the throttled `node3009` and `node3209`, the H100 NVL
nodes `node1708`, `node1709`, and `node4508`, `node2801` (failed CUDA
initialization), and `node3409` (half the expected update rate). From a worktree at
the source commit, each run was submitted as below; the runtime override gives
acceptance a 96-hour qualification horizon.

```bash
for run in r501f5cca0d4c r536dee0929d5 r2459b843ca81; do
  TRANSFORMER_ALLOCATION_SECONDS=345600 sbatch --parsable --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --gres=gpu:h100:1 --exclude=node3009,node3209,node1708,node1709,node4508,node2801,node3409 \
    scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
done
```

## Coefficient forms and forget gate

Three degree-four runs copy `query-m4-head-scale` (`r2b22f2ff6461`) and change one part
of its query attention; see the [coefficient forms](results/pretraining/parametrizations/activations/coefficient_forms/README.md)
and [forget gate](results/pretraining/fox_alibi/forget_gate/README.md) topics.

| Run | Label | Change |
| --- | --- | --- |
| `r1d578d107115` | pure-tanh-m4 | `attention_coefficient_activation: pure_tanh`, unscaled, no `b` or `a` |
| `r917f3650296e` | affine-sigmoid-m4 | `attention_coefficient_activation: affine_sigmoid` |
| `r111843b4c7cc` | query-m4-forget-gate | `attention_forget_gate: true` on `attention_backend: blocked` |

Pure tanh and affine sigmoid launch from `worktrees/coefficient-forms-4b`, and the forget
gate from `worktrees/forget-gate-4b` (branch `claude/forget-gate-4b`), whose diagnostics
summarize the gate's per-head statistics. After committing the inputs, submit each run on
one B300 or H100, excluding the B200 node `shiba` (and, for the slower blocked forget gate,
the H100 PCIe node `mastiff`):

```bash
sbatch --parsable --partition=<standard|long> --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name=<run_id> \
  --output=experiments/transformer_pp/runs/<run_id>/training.log \
  --error=experiments/transformer_pp/runs/<run_id>/training.log \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
  experiments/transformer_pp/runs/<run_id>/config.yaml "$(git rev-parse HEAD)" 1 B300,H100
```

Each record's `submission` holds its exact command and partition.

The degree-eight gate without RoPE, `r9353f554b917` (`query-m8-forget-gate-no-rope-wdecay`),
copies `query-m8-dk64-w-decay` (`r25fffc16c2f3`) and changes only
`attention_forget_gate: true`, `positional_encoding: none`, and
`attention_backend: blocked`. Its home cluster is ORCD (branch
`claude/forget-gate-m8-orcd`); from the worktree root, on one H100:

```bash
run=r9353f554b917
sbatch --parsable --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
  --gres=gpu:h100:1 --exclude=node3009,node3209,node2900,node1708,node1709,node4508,node2801,node3409 \
  scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
```

## Forget gate on softmax and exp

Four runs add the forget gate of `query-m4-forget-gate-no-rope` (`attention_forget_gate: true`:
the Forgetting Transformer decay with Gated DeltaNet's gate) to `softmax-head-scale`
(`r9040f12f3d80`) and `exp-head-scale` (`r6a76e7fbde45`), without RoPE. Each weight's score
gains `L_t - L_i`: `softmax(s + D)` or `exp(s + D)`, the latter with per-head output
RMSNorm as in its source. Two use no positional encoding; two use PaTH (PaTH-FoX). See the
[forget gate topic](results/pretraining/fox_alibi/forget_gate/README.md).

| Run | Label | Source | Positions | Backend |
| --- | --- | --- | --- | --- |
| `r5adc29a91e3b` | softmax-forget-gate-no-rope | `r9040f12f3d80` | none | blocked |
| `r183f08346ddc` | exp-forget-gate-no-rope | `r6a76e7fbde45` | none | blocked |
| `r14db6f0e8592` | softmax-path-forget-gate | `r9040f12f3d80` | PaTH | fused (FLA's gated kernels) |
| `rafcf22b799ed` | exp-path-forget-gate | `r6a76e7fbde45` | PaTH | fused (FLA's gated kernels) |

Home cluster: **Kennel**. All four are complete; each record holds its launch commit.
After committing the inputs, submit each on one B300 or H100 SXM, excluding the H100 PCIe
node `mastiff` and the B200 node `shiba`, with the PaTH runs at `nice` 1,000 so that
polynomial-attention runs schedule first, and the partition (`standard` or `long`) chosen
from the live allowance:

```bash
for run in r5adc29a91e3b r183f08346ddc r14db6f0e8592 rafcf22b799ed; do
  case $run in r14db6f0e8592|rafcf22b799ed) nice=1000 ;; *) nice=0 ;; esac
  sbatch --parsable --partition=<standard|long> --nice=$nice --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=mastiff,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
```

Each record's `submission` holds its exact (re)submission, and its `attempts` the partition
and node of every allocation.

## Original FoX sigmoid gate

Four runs replace the Gated DeltaNet gate of the no-RoPE forget-gate runs with the
Forgetting Transformer's own gate (`attention_forget_gate_form: sigmoid`):
`log alpha_t = log sigmoid(x_t w_f + b_f)` per layer and head, with the paper's
initialization `w_f ~ N(0, 0.02^2)` and `b_f = 0`; `w_f` takes weight decay and `b_f` does
not. Everything else is copied from the source. The softmax run `reeb92d46a95d` also drops QK
normalization (`qk_norm: false`, plain scores), matching FoX (LLaMA), while `rac200ce11221` keeps
it, so the gate is its only change; exp and query keep
the canonical QK RMSNorm with a learned head scale and per-head output RMSNorm. See the
[forget gate topic](results/pretraining/fox_alibi/forget_gate/README.md).

| Run | Label | Source | Changes from the source | Backend |
| --- | --- | --- | --- | --- |
| `reeb92d46a95d` | softmax-sigmoid-forget-gate-no-rope-plain-qk | `r5adc29a91e3b` | sigmoid gate, plain scores | blocked |
| `rdd3e9cb3bb80` | exp-sigmoid-forget-gate-no-rope | `r183f08346ddc` | sigmoid gate | blocked |
| `rfa9636279199` | query-m4-sigmoid-forget-gate-no-rope-w-decay | `r4a80e28ce0a7` | sigmoid gate | blocked |
| `rac200ce11221` | softmax-sigmoid-forget-gate-no-rope-qk-norm | `r5adc29a91e3b` | sigmoid gate | blocked |

Home cluster: **Kennel**. Each record holds its launch commit, its exact `submission`, and
the partition and node of every allocation. Submit each on one B300 or H100; the blocked
softmax run's H100 pilot projects beyond a 24-hour allocation, so it runs on `long` with a
48-hour limit:

```bash
for run in reeb92d46a95d rdd3e9cb3bb80 rfa9636279199; do
  case $run in reeb92d46a95d) partition=long time=48:00:00 ;; *) partition=standard time=24:00:00 ;; esac
  sbatch --parsable --partition=$partition --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=$time --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
```

`rac200ce11221` runs from `worktrees/fox-sigmoid-qknorm`, branch `codex/fox-sigmoid-qknorm`, on one
B300, matching its control's GPU type:

```bash
sbatch --parsable --partition=standard --gres=gpu:b300:1 --nodelist=akita \
  --cpus-per-task=16 --mem=128G --time=24:00:00 --job-name=rac200ce11221 \
  --output=experiments/transformer_pp/runs/rac200ce11221/training.log \
  --error=experiments/transformer_pp/runs/rac200ce11221/training.log \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
  experiments/transformer_pp/runs/rac200ce11221/config.yaml "$(git rev-parse HEAD)" 1 B300
```

## Static coefficients with FoX NoPE

`r17fd7f040bff` replaces the query-dependent coefficient generator of the FoX NoPE control
`r4a80e28ce0a7` with learned static degree-four coefficients per layer and head. The recipe keeps
the control's factorial scaling, gate initialization, QK and output RMSNorm, seed, context,
optimizer and 7,570-update budget. Weight decay 0.1 applies to the gate projection; the static
coefficients and the gate's rates and biases are exempt. The comparison is in the
[forget-gate topic](results/pretraining/fox_alibi/forget_gate/README.md#static-coefficients-with-fox-nope).

Home cluster: Kennel. It runs from `worktrees/static-fox-nope-m4`, branch
`codex/static-fox-nope-m4`, with its own locked environment. The experiment adapter
(`static_fox_acceptance.py`) pins the source recipe, verifies the shared initial parameters and
decay masks, and requires the full shared acceptance before training:

```bash
run=r17fd7f040bff
sbatch --parsable --partition=long --gres=gpu:h100:1 --cpus-per-task=16 --mem=128G \
  --time=48:00:00 --exclude=akita,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.static_fox_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
```

## Context length

The [context-length topic](results/pretraining/scalings/context_length/README.md) compares the
attention variants trained at 4,096 tokens with their 2,048-token partners.

### Training at 4,096 tokens

A 4,096-token run copies its 2,048-token reference recipe and changes only the context:
`model.max_seq_len` 4,096, `data.sequence_length` 4,097, `data.batch_size` 128 and global
microbatch 8, reading `/data/cl/u/rafah/home/datasets/fineweb_12b_seq4097` (the same token
stream re-cut into 4,097-token rows; its README gives the construction). Tokens per update
(524,288), the update count, warmup, learning rates, validation cadence and validation tokens
(19 × 128 sequences, 9,961,472 tokens) stay the same, so a 1× run is still 7,570 updates.
`runs.csv` records each run's `context_length`.

| 4,096-token run | Label | 2,048-token partner |
| --- | --- | --- |
| `r636f433be44f` | `softmax-head-scale-4k` | `r9040f12f3d80` |
| `r2047d29a0d9f` | `exp-head-scale-4k` | `r6a76e7fbde45` |
| `r339a31ad8d4b` | `fixed-m4-head-scale-4k` | `r816ab0fbe119` |
| `r738b35a8e314` | `query-m4-wdecay-4k` | `rca97cc9db8f2` |
| `r58efc973ff28` | `query-m4-forget-gate-no-rope-wdecay-4k` | `r4a80e28ce0a7` |

The forget-gate partner's recipe sets `attention_coefficient_key_kernel_weight_decay: false`,
a key this scaffold does not define; it only applies to query-key coefficients, so the
4,096-token recipe omits it. Each run uses one GPU. The forget gate runs on the blocked
reference backend, whose cost grows with the context, so it requests 48 hours on `long`
and a B300:

```bash
for run in r636f433be44f r2047d29a0d9f r339a31ad8d4b r738b35a8e314; do
  sbatch --parsable --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=mastiff,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
sbatch --parsable --partition=long --gres=gpu:b300:1 --cpus-per-task=16 --mem=128G --time=48:00:00 \
  --job-name=r58efc973ff28 --output=experiments/transformer_pp/runs/r58efc973ff28/training.log \
  --error=experiments/transformer_pp/runs/r58efc973ff28/training.log \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
  experiments/transformer_pp/runs/r58efc973ff28/config.yaml "$(git rev-parse HEAD)" 1 B300
```

## Fixed linear attention

`rd434701f3492` is the raw signed linear attention sanity check: fixed `p(s) = s`,
using `attention_degree: 1`, `attention_coefficients: fixed`, and
`attention_fixed_coefficients: [0.0, 1.0]`. It preserves the exp control
`r6a76e7fbde45`'s RoPE, canonical QK setup, head RMSNorm output, initialization,
seed, optimizer, data, 2,048-token context, and 7,570-update budget.
The [fixed-linear topic](results/pretraining/alternative_attention/fixed_kernels/fixed_linear/README.md) records the
question and explicit control selection. The existing Mosaic polynomial kernel
runs the model; coefficients are constants and never enter optimizer state.

Home cluster: Kennel. Isolated branch `codex/fixed-linear-1x`, worktree
`worktrees/fixed-linear-1x`, with its own locked CUDA 12 and CUDA 13 environments.
Full shared acceptance must pass before training. Submit from that worktree after
committing inputs and checking the live standard/long allowance:

```bash
run=rd434701f3492
sbatch --parsable --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
```

## Sigmoid and softplus attention

The [pointwise attention topic](results/pretraining/alternative_attention/fixed_kernels/pointwise_attention/README.md)
compares sigmoid `r88d8654a8a1d` and softplus `r266c5dd1f935` with exp control
`r6a76e7fbde45` at the 15-layer width-896 shape. Each replaces only `exp(s)` in
the unnormalized causal weighted sum, preserving QK RMSNorm, RoPE, output head
RMSNorm, all 198,453,586 trainable parameters, initialization, optimizer, data,
and 7,570-update budget. Fixed degree-one coefficients `[0, 1]` after the score
transform implement the functions without a learned coefficient generator.

Both runs sum input embedding gradients for repeated tokens in FP32. The
historical exp control summed them in BF16.

Home cluster: Kennel. Branch `codex/pointwise-attention-baselines`, worktree
`worktrees/pointwise-attention-baselines`. The shared Mosaic transformed kernels
run on one B200 per job. The [acceptance adapter](pointwise_attention_acceptance.py)
pins the exp recipe and exact initialization/decay mask, qualifies the pointwise
kernels, and requires a full-recipe pilot and fresh-process resume before training.
Submit from the worktree after committing its frozen inputs and checking the
live standard/long allowance; the launcher records each execution attempt:

```bash
for run in r88d8654a8a1d r266c5dd1f935; do
  sbatch --parsable --partition=standard --nodelist=shiba \
    --exclude=collie,samoyed,doodle,terrier,akita,mastiff,dogo \
    --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=24:00:00 \
    --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.pointwise_attention_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200
done
```

## Score functions of the exponential and raw-score zero constants

Six runs at the reference shape and 1x budget, opened 2026-11-19 on Kennel (branch
`claude/score-function-runs`, worktree `worktrees/score-function-runs`). The first three change
only the exp control `r6a76e7fbde45`'s weight `exp(s)`
([scaffold](../../scaffolds/transformer/README.md#attention-pieces-and-recipe-receipts)); results go
to the [pointwise attention topic](results/pretraining/alternative_attention/fixed_kernels/pointwise_attention/README.md). The other three
repeat the softplus zero-constant runs with raw scores; results go to the
[zero_constant results](results/pretraining/other/zero_constant/README.md).

| Run | Label | Weight or change | Partner |
| --- | --- | --- | --- |
| `rbd24b948a240` | `exp-softplus-prefactor` | `softplus(s) exp(s)` | exp `r6a76e7fbde45` |
| `rd7c9f610e9dc` | `exp-sigmoid-prefactor` | `sigmoid(s) exp(s)` | exp `r6a76e7fbde45` |
| `r0dd96f88d9f8` | `exp-softplus-input` | `exp(softplus(s)) = 1 + exp(s)` | exp `r6a76e7fbde45` |
| `r81b5ebb23a51` | `query-m8-zero-constant-w-decay` | query, c_0 = 0, raw scores | softplus `rb5b604ae829a` |
| `r37fb1c7bb6db` | `static-m8-zero-constant` | static, c_0 = 0, raw scores | softplus `rc28ef4dbe26d` |
| `rc379a8f30f5b` | `sos-m8-zero-constant-w-decay` | query SoS, U_0 = V_0 = 0, raw scores | softplus `r7d5baf55104e` |

Each recipe is its partner's (`derive_recipe.py --partner`) with only the named setting changed: the
exp variants set `attention_score_prefactor` or `attention_score_transform` on the fused kernel and
add the current gradient-event capture, which the October exp control predates; the zero-constant
variants set `attention_score_transform: identity` on the Mosaic kernels. Like the sigmoid and softplus
runs, all six sum repeated-token embedding gradients in FP32, unlike the historical exp control. The
exp variants' acceptance is the generic one, with the fused score-function GPU gates; the zero-constant
variants use [their adapter](softplus_zero_constant_acceptance.py), which pins the same parents as the
softplus runs. Submitted from the worktree on one GPU each:

```bash
for run in rbd24b948a240 rd7c9f610e9dc r0dd96f88d9f8 r81b5ebb23a51; do
  case $run in r81b5ebb23a51) adapter=softplus_zero_constant_acceptance ;; *) adapter=acceptance ;; esac
  sbatch --parsable --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=24:00:00 \
    --exclude=mastiff,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$adapter" \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
for run in r37fb1c7bb6db rc379a8f30f5b; do
  sbatch --parsable --partition=long --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=24:00:00 \
    --exclude=collie,samoyed,doodle,terrier --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.softplus_zero_constant_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300,H100
done
```

## ALiBi-style constant decay without RoPE

The [alibi_decay topic](results/pretraining/fox_alibi/alibi_decay/README.md) pretrains
`query-m4-alibi-no-rope` (`r8d4fc24ef537`): the FoX-without-RoPE recipe of
`r82a80d3091e2` with `attention_forget_gate_form: constant`, one learned decay rate per
layer and head starting at ALiBi's slopes, on the blocked backend. It requests a B300 on
`long`, like its control:

```bash
sbatch --parsable --nice=0 --partition=long --gres=gpu:b300:1 --cpus-per-task=16 --mem=128G \
  --time=48:00:00 --job-name=r8d4fc24ef537 \
  --output=experiments/transformer_pp/runs/r8d4fc24ef537/training.log \
  --error=experiments/transformer_pp/runs/r8d4fc24ef537/training.log \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
  experiments/transformer_pp/runs/r8d4fc24ef537/config.yaml "$(git rev-parse HEAD)" 1 B300
```

## ALiBi on softmax and exp

Two runs put ALiBi with its fixed slopes on the exponential kernels without RoPE. Each copies
the no-RoPE forget-gate run on its kernel and changes the gate to
`attention_forget_gate_form: constant` with `attention_forget_gate_constant_rate: fixed`:
every score gains `-m_h (t - i)`, `m_h = 2^(-8 h / 14)` for heads `h = 1..14` in every layer,
with no trainable parameter. `softmax(s - m_h (t - i))` is ALiBi; exp keeps its per-head output
RMSNorm, evaluated with the row-maximum shift and the max-abs prescale. `records create` set the causal
strips (`attention_blocked_implementation: strips`), where the sources trained on the scan. See the
[alibi_decay topic](results/pretraining/fox_alibi/alibi_decay/README.md).

| Run | Label | Source | Kernel | Parameters |
| --- | --- | --- | --- | ---: |
| `ref652c257797` | softmax-alibi-fixed-no-rope | `r5adc29a91e3b` | softmax | 198,440,146 |
| `rcb0ee48a6e75` | exp-alibi-fixed-no-rope-row-max-max-abs-head-rms | `r183f08346ddc` | unnormalized exp | 198,453,586 |

Home cluster: **Kennel**. GPU acceptance runs `tests/test_constant_decay.py`'s 2,048-token
BF16 strips cases against FP64 ALiBi before training. From the isolated
`claude/alibi-softmax-exp` worktree, after committing the inputs, submit the softmax run on one B300 or
H100 SXM, excluding the H100 PCIe node `mastiff` (the strips' FoX softmax ran 11.7 s per update
there, past 24 hours for 7,570 updates) and the B200 node `shiba`, with the partition
(`standard` or `long`) chosen from the live allowance. The exp run is launched with the
[max-abs runs](#max-abs-alibi-exp-and-12-layer-width-640-4x-runs).

```bash
run=ref652c257797
sbatch --parsable --partition=<standard|long> --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --time=24:00:00 --exclude=mastiff,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
```

## Query-dependent distance decay

`r3e26412b2811` is one from-scratch ablation of FoX NoPE + W decay control
`r4a80e28ce0a7`: replace the cumulative product of intervening gates by
`alpha[t,h] ** (t-i)`. All other scientific settings are identical to the control,
including degree four, factorial coefficient scaling, gate/coefficients initialization,
seed 42, QK RMSNorm, attention-output RMSNorm, 2,048-token context, 7,570 updates,
and the AdamW masks. The [query-distance topic](results/pretraining/fox_alibi/query_distance_decay/README.md)
holds the pinned control and ablation, methods, and best/terminal comparison.

Home cluster: Kennel. Run from `worktrees/query-distance-decay-1x`, branch
`codex/query-distance-decay-1x`, using its own locked CUDA environments. The adapter
checks the full recipe against the source and requires all 199,585,066 initial
parameters to match the source initialization hash. Full shared acceptance includes
CPU/GPU references and gradients, initialization, a full-recipe timing pilot, and
checkpoint resume. After successful training, the wrapper refreshes the comparison
selection and generates the validation-best and terminal PPL table.

After committing inputs and checking live scheduler allowances:

```bash
run=r3e26412b2811
sbatch --parsable --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  experiments/transformer_pp/query_distance_decay.sbatch \
  experiments.transformer_pp.query_distance_decay_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
```

## Endpoint gate ablations

`r02f984133092` adds a zero-initialized key projection to the query-distance gate;
`r4f169e5370da` replaces its softplus rate by a sigmoid rate, matching zero-input
rates at initialization. Both use the full m = 4, NoPE + W decay recipe of
`r3e26412b2811` with 7,570 updates and query-only polynomial coefficients, on the
Mosaic decay kernels (`model.attention_backend: mosaic`), which compute the same
weights as the control's blocked reference. Methods, initialization details, pinned
controls, kernel throughput, and results live in the
[query-distance topic](results/pretraining/fox_alibi/query_distance_decay/README.md).

Home cluster: Kennel. Branch `codex/endpoint-decay-ablations`, worktree
`worktrees/endpoint-decay-ablations`. Sync both locked CUDA environments as in
[CLUSTERS.md](../../CLUSTERS.md). The adapter verifies the pinned control recipe
(apart from the attention backend) and full initialization identity apart from the
declared gate change. Shared acceptance runs the Mosaic decay-kernel GPU tests on the
allocated GPU, initialization, full-recipe throughput, and fresh-process checkpoint
resume before production training.

After committing inputs and checking scheduler allowances, submit each run
independently from that worktree. Measured H100 updates project 5-8 hours, so the
runs use `standard`. `akita` is excluded while its NVSwitch fabric manager is down
(CUDA initialization fails there), which also leaves the B300 kernels unqualified:

```bash
for run in r02f984133092 r4f169e5370da; do
  sbatch --parsable --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=akita,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.endpoint_decay_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
```

## FoX with PaTH

`r74495b47d226` combines the degree-four query polynomial, PaTH position encoding,
and FoX forget gate, with 1× training (7,570 updates) and projection weight decay.
Its question and selection are in the [forget-gate topic](results/pretraining/fox_alibi/forget_gate/README.md).
It uses one GPU on Kennel from `worktrees/fox-path-1x`, branch `codex/fox-path-1x`.
The shared acceptance procedure runs the new gated-kernel checks, initialization
and optimizer checks, a full-recipe pilot, and fresh-process resume before training.
After committing the frozen execution set and checking live scheduler allowances:

```bash
run=r74495b47d226
sbatch --parsable --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
```

## Coefficient release

`rd40b46f5dc9b` and `rcc4f4e5d7abb` copy the degree-eight query + W decay run
`r25fffc16c2f3`; `r1c72e8860ade` and `r991a756da7a9` copy the degree-eight static run
`r9c69dd7cfc8d`. Each adds only `optim.coefficient_release_*`: the learned coefficients stay
at their Taylor initialization until update 455, then train, all at once (`all`) or one order
at a time from order 0 through update 1,500 (`by_order`). The schedule and its masks are
described in the [scaffold README](../../scaffolds/transformer/README.md#coefficient-release-schedule);
question, controls and results are in the
[coefficient-release topic](results/pretraining/polynomial/coefficient_optimization/coefficient_release/README.md).

Home cluster: Kennel. Branch `claude/coefficient-release`, worktree
`worktrees/coefficient-release`. After committing the inputs and checking live allowances,
submit each run independently; the standard lane takes three and `long` the fourth:

```bash
for run in rd40b46f5dc9b rcc4f4e5d7abb r1c72e8860ade r991a756da7a9; do
  case $run in r991a756da7a9) partition=long ;; *) partition=standard ;; esac
  sbatch --parsable --partition=$partition --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
```

## Spline attention

`r7e4193fcafbd` (static) and `rf303a5f94487` (query + W decay) replace the degree-four
polynomials of `r4339a245820e` and `rca97cc9db8f2` by quartic B-splines on the fixed knots
[-32, -6, 0, 6, 32], started exactly at T4, on the blocked strips backend
(`model.attention_kernel_basis: bspline`; scaffold README, "B-spline score function").
Question, recipe, controls and results are in the
[spline attention collection](results/pretraining/alternative_attention/piecewise_kernels/splines/spline_attention/README.md).

`rb1a3a991da6c` calibrates the knots from the two controls' scores at initialization and at their
retained checkpoints, with forward-only diagnostics on training examples. Home cluster: Kennel. Run it
from its isolated worktree after syncing the environment and committing the execution files; the
launcher requests one H100 in `standard`, freezes the execution set, and checks the diagnostic statistics
against an explicit reference before processing model snapshots:

```bash
uv sync --project scaffolds/transformer --locked --extra cuda --link-mode hardlink
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m pytest -q experiments/transformer_pp/tests/test_calibrate_spline_scores.py
sbatch --parsable --job-name=spline-score-calibration \
  --output="$PWD/experiments/transformer_pp/runs/rb1a3a991da6c/training.log" \
  experiments/transformer_pp/calibrate_spline_scores.sbatch \
  "$PWD" "$(git rev-parse HEAD)" rb1a3a991da6c
```

The affine-initialization comparison uses `r325f7d64b940` (static) and
`r2de7f1f4c9ce` (query + W decay), starting from f(s) = 1 + s/4 while preserving
the paired spline recipes. See the collection above for the exact coefficients, controls
and validation checks.

Home cluster: Kennel. Branch `codex/spline-affine-init`, worktree
`worktrees/spline-affine-init`. Each independent one-B300 run is expected to fit
`standard`'s 24-hour limit (source runs took about 11 and 12 hours). Check live
standard/long allowances before submission and commit all frozen inputs first:

```bash
for run in r325f7d64b940 r2de7f1f4c9ce; do
  sbatch --parsable --partition=standard --gres=gpu:b300:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.spline_affine_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300
done
```

The quadratic-initialization comparison uses `r3ba9a42b7abd` (static) and
`r2c5883395415` (query + W decay), starting from f(s) = 1 + s + s²/2 while
preserving the paired spline recipes. The same topic records the exact initial
coefficients and the additional pilot check for actual coefficient movement.
Home cluster: Kennel. Branch `codex/spline-quadratic-init`, worktree
`worktrees/spline-quadratic-init`. After checking the live allowances and
committing frozen inputs, submit each independently (the second entry uses
`long` while the four-GPU `standard` allowance is committed):

```bash
for allocation in r3ba9a42b7abd:standard r2c5883395415:long; do
  run=${allocation%:*}
  partition=${allocation#*:}
  sbatch --parsable --partition="$partition" --gres=gpu:b300:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.spline_quadratic_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300
done
```

The scaled binomial-quartic comparison uses `ra4c3ada624af` (static) and
`r78fa0d682f44` (query + W decay), starting from f(s) = (1 + s/4)⁴ / 16.
The [spline attention collection](results/pretraining/alternative_attention/piecewise_kernels/splines/spline_attention/README.md) records its
exact coefficients, controls, unchanged scientific settings, and qualification.
Home cluster: Kennel. Branch `codex/spline-binomial-init`, worktree
`worktrees/spline-binomial-init`. Each independent job accepts one B300 or H100
and uses an available `standard` slot after checking live allowances. Resumptions
use the frozen launch commit below and the existing checkpoint; acceptance runs
on the allocated GPU type before training resumes. Follow `CLUSTERS.md` for
unavailable nodes and hardware exclusions.

```bash
for run in ra4c3ada624af r78fa0d682f44; do
  sbatch --parsable --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=collie,samoyed,doodle,terrier,shiba,mastiff --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.spline_binomial_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" 87c6a91a9f63d6f986d3bb1cccad79232dab81af 1 B300,H100
done
```

## Execution and records

Home cluster: **Kennel**, except the query–key pretraining runs, the five ORCD 2.5× runs
above, the eight degree-scaling runs at `m = 2-4`, and the coefficient-oracle fit
`r043b150cde03` (ORCD). Data manifests live under
`/data/cl/u/rafah/home/datasets/fineweb_12b/`; common hashes are in `sweep.yaml`.
Retained checkpoints and logs live under this study in the primary Kennel checkout, or
for ORCD runs under ORCD's artifact root, at the locations recorded in each run. The frozen recipe and execution record
identify the source commit, dependency lock, source checkpoint, and submitted
command. Reproducing a completed execution uses that recorded source; a fresh
execution receives a new ID and its own frozen recipe.

Develop and execute new runs in an isolated worktree with its own locked
environments. Consult [CLUSTERS.md](../../CLUSTERS.md) for allocation, storage,
and CUDA environments, and [AGENTS.md](../../AGENTS.md) for lifecycle rules.

From the repository/worktree root:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records index experiments/transformer_pp
scaffolds/transformer/.venv/bin/python -m scaffolds.records validate experiments/transformer_pp rc95f2055e96d
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/results/diagnostics/overfitting/coefficient_oracle
```

Refresh selection pins only after an intentional update to their scientific inputs.

## Per-order query-distance FoX gates

The [query-distance exploratory comparison](results/pretraining/fox_alibi/query_distance_decay/README.md)
adds query (`r507193d47450`) and query–key (`r03be769d2069`) gates independently
for orders 0–4. Both retain their shared-gate controls' full Transformer++ recipe
and 1× budget, on the Mosaic per-order decay kernels (`model.attention_backend:
mosaic`), which compute the same weights as the blocked reference. Home cluster:
Kennel. Use one H100 per run on a 24-hour `standard` or `long` allocation;
acceptance's pilot measures the update time and stops before training if the run
would not fit. Exclude `akita`: on B300 both per-order updates are slower than on
either H100, and the query–key run would not fit 24 hours (see the topic's
[attention kernels](results/pretraining/fox_alibi/query_distance_decay/README.md#attention-kernels)).
These jobs have no scheduling dependencies on each other.

From the isolated `codex/degree-dependent-fox` worktree, after committing its
frozen execution set:

```bash
for run in r507193d47450 r03be769d2069; do
  sbatch --parsable --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=akita,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.per_order_decay_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
```

The adapter pins each control's recipe and rejects unrelated scientific changes.
It collapses duplicate order axes, removes the zero key projection when present,
and verifies the full original query-control initialization fingerprint.
Production begins only after CPU/GPU correctness, initialization, the full-recipe
pilot and checkpoint-resume checks pass. The shared launcher records the allocated
GPU, actual source commit, frozen-set hash, timings, and acceptance outcomes.

### Degree eight

The [degree-eight pair](results/pretraining/fox_alibi/query_distance_decay/README.md#degree-eight)
trains the shared query gate (`r9320e5cd3071`: the recipe of `r3e26412b2811` at degree
eight) and per-order query gates (`r20fe6fe864bc`: `r507193d47450` at degree eight) on the
Mosaic decay kernels. Home cluster: Kennel. Use one H100 per run on a 24-hour `standard`
or `long` allocation; acceptance's pilot measures the update time and stops before
training if the run would not fit. Both runs accept only H100. B300 cannot hold the
per-order gates at degree eight at this shape; it could run the shared gate, but that run
uses H100 too, so that the pair trains on the same GPU type. These jobs have no
scheduling dependencies on each other.

`query_distance_degree_acceptance` pins the recipe of `r3e26412b2811`, allows degrees eight
and twelve on the Mosaic backend, and requires every initial parameter to equal those of
cumulative FoX `r9353f554b917` at the same seed. `per_order_decay_acceptance` pins
`r9320e5cd3071` as the per-order run's shared-gate control, collapses the nine duplicated
order axes, and verifies the control's initialization fingerprint.

From the isolated `claude/per-order-m8` worktree, after committing its frozen execution set:

```bash
submit() {  # run ID, acceptance adapter
  sbatch --parsable --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=akita,collie,samoyed,doodle,terrier,shiba --job-name="$1" \
    --output="experiments/transformer_pp/runs/$1/training.log" \
    --error="experiments/transformer_pp/runs/$1/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$2" \
    "experiments/transformer_pp/runs/$1/config.yaml" "$(git rev-parse HEAD)" 1 H100
}
submit r9320e5cd3071 query_distance_degree_acceptance
submit r20fe6fe864bc per_order_decay_acceptance
```

### Degree twelve

The [degree-twelve pair](results/pretraining/fox_alibi/query_distance_decay/README.md#degree-twelve)
trains the shared query gate (`r47bfe39ce9b4`: the recipe of `r9320e5cd3071` at degree
twelve) and per-order query gates (`rfe140c073b2f`: `r47bfe39ce9b4` with per-order gates) on
the Mosaic decay kernels. Home cluster: Kennel. Use one H100 per run on a 24-hour allocation,
in the partition chosen at launch from the live `standard` and `long` allowances
([CLUSTERS.md](../../CLUSTERS.md)); acceptance's pilot measures the update time and stops
before training if the run would not fit. Both runs accept only H100: B300 cannot hold the
per-order gates at degree twelve, and the shared-gate run uses H100 too, so that the pair
trains on the same GPU type. These jobs have no scheduling dependencies on each other.

`query_distance_degree_acceptance` also allows degree twelve; no FoX run exists at that
degree, so it requires every initial parameter to equal those of the cumulative FoX recipe
`r9353f554b917` at degree twelve, built at the same seed. `per_order_decay_acceptance` pins
`r47bfe39ce9b4` as the per-order run's shared-gate control, collapses the thirteen duplicated
order axes, and verifies the control's initialization fingerprint.

From the isolated `claude/per-order-m12` worktree, after committing its frozen execution set
and setting the partition:

```bash
PARTITION=standard,long  # chosen at launch from the live allowances
submit() {  # run ID, acceptance adapter
  sbatch --parsable --partition="$PARTITION" --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=akita,collie,samoyed,doodle,terrier,shiba --job-name="$1" \
    --output="experiments/transformer_pp/runs/$1/training.log" \
    --error="experiments/transformer_pp/runs/$1/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$2" \
    "experiments/transformer_pp/runs/$1/config.yaml" "$(git rev-parse HEAD)" 1 H100
}
submit r47bfe39ce9b4 query_distance_degree_acceptance
submit rfe140c073b2f per_order_decay_acceptance
```

### Query–key gates at degrees eight and twelve

The [per-order query–key pair](results/pretraining/fox_alibi/query_distance_decay/README.md#per-order-query-key-gates-at-degrees-eight-and-twelve)
gives the per-order query runs the per-order query–key gates of `r03be769d2069`. Each run
changes only its twin's `model.attention_forget_gate_conditioning` to `query_key`; the key
projections start at zero, so it starts exactly as the twin.

| Run | Twin | Degree | Parameters | Allocation |
| --- | --- | ---: | ---: | --- |
| `r227b0ed7c605` | `r20fe6fe864bc` | 8 | 203,541,466 | `standard`, 24 hours, H100 SXM only (`mastiff` excluded) |
| `rc2f9273c49cc` | `rfe140c073b2f` | 12 | 205,802,746 | `long`, 48 hours, either H100 |

Home cluster: Kennel. Use one H100 per run: B300 holds per-order query–key gates only up to
degree six at `d_K = 64` and 2,048 tokens. Key dependence makes every order's rate a function of
each query–key pair, so its extra cost grows with the number of orders. At degree four (five
orders), per-order query–key updates take 2.43 s longer than per-order query updates on H100
SXM (5.19 vs 2.76 s) and 3.33 s longer on H100 PCIe (7.70 vs 4.38 s). Adding that cost per
order to the twins' measured updates (5.70 s at degree eight on PCIe, 5.15 s at degree twelve
on SXM, converted to the other GPU by degree four's per-order query ratio) gives, for the 7,570
training updates:

| Degree | H100 SXM (`dogo`) | H100 PCIe (`mastiff`) |
| ---: | ---: | ---: |
| 8 | 8.0 s/update, about 17 hours | 11.7 s/update, about 25 hours |
| 12 | 11.5 s/update, about 24 hours | 16.8 s/update, about 35 hours |

Acceptance's pilot stops before training when its projection of the whole run exceeds the
allocation less a 2-hour reserve: 22 hours of a 24-hour allocation, 46 of a 48-hour one. Degree
eight therefore trains on `standard` with `mastiff` excluded, and degree twelve on `long` on
either H100. These jobs have no scheduling dependencies on each other.

`per_order_decay_acceptance` pins the shared query gates `r9320e5cd3071` and `r47bfe39ce9b4`
as the controls (no shared query–key gate runs at these degrees) and allows exactly two
differences from them: per-order gates and query–key conditioning. A Mosaic control's
variant must also train on the Mosaic kernels. At initialization it collapses the duplicated
order axes to the control's gate, requires every per-order key projection to be exactly zero,
removes it, and verifies the control's fingerprint (passing on CPU for both recipes).
Acceptance runs all of `test_per_order_decay.py`, whose GPU cases include query–key gates at
degrees eight and twelve and twelve's top orders alone, and `test_endpoint_decay.py`.

From the isolated `claude/per-order-query-key` worktree, after committing its frozen
execution set and checking live allowances:

```bash
submit() {  # run ID, partition, time limit, excluded nodes
  sbatch --parsable --partition="$2" --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time="$3" --exclude="$4" --job-name="$1" \
    --output="experiments/transformer_pp/runs/$1/training.log" \
    --error="experiments/transformer_pp/runs/$1/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.per_order_decay_acceptance \
    "experiments/transformer_pp/runs/$1/config.yaml" "$(git rev-parse HEAD)" 1 H100
}
NOT_H100=akita,collie,samoyed,doodle,terrier,shiba
submit r227b0ed7c605 standard 24:00:00 "$NOT_H100,mastiff"  # about 25 hours on H100 PCIe
submit rc2f9273c49cc long 48:00:00 "$NOT_H100"
```

## Query-distance gates on softmax and exp

How much is the input dependence of the decay slope worth on the exponential kernels? Two runs
copy the no-RoPE forget-gate run on their kernel and change only
`attention_forget_gate_mode: query_distance`: every score gains `(t - i) log alpha_t`, the
query token's own rate times the distance (ALiBi with a learned, input-dependent slope per query
token), in place of FoX's `L_t - L_i`. Softmax normalizes the decayed scores; exp keeps its
per-head output RMSNorm. The gate, its 188,580 parameters and their initialization are FoX's.
`records create` set the causal strips (`attention_blocked_implementation: strips`), where the
controls trained on the scan. Question, comparators and results are in the
[alibi_decay topic](results/pretraining/fox_alibi/alibi_decay/README.md#softmax-and-exp-with-query-distance-gates).

| Run | Label | Control | Kernel | Parameters |
| --- | --- | --- | --- | ---: |
| `r208110a25271` | softmax-query-distance-no-rope | `r5adc29a91e3b` | softmax | 198,628,726 |
| `r17444ad0f60e` | exp-query-distance-no-rope | `r183f08346ddc` | unnormalized exp | 198,642,166 |

`exponential_query_distance_acceptance` pins each control's recipe by SHA256 and allows only the
decay mode, the strips, and execution locations and labels. Every initial parameter must equal the
control's at seed 42: the adapter pins the control recipe's initialization fingerprint, computed
on CPU. Acceptance runs `tests/test_exponential_query_distance.py` on CPU, and its 2,048-token BF16
strips cases against FP64 on the GPU, before training.

Home cluster: **Kennel**. From the isolated `claude/data-dependent-gates` worktree, after committing
the inputs, submit each on one B300 or H100 SXM, excluding the H100 PCIe node `mastiff` (the strips
are too slow there) and the B200 node `shiba`, with the partition (`standard` or `long`) chosen
from the live allowance. The ALiBi pair trained on the same strips in 8.9 h (B300) and 11.3 h
(H100 SXM); the pilot projects each run's time and refuses an allocation it would not fit.

```bash
for run in r208110a25271 r17444ad0f60e; do
  sbatch --parsable --partition=<standard|long> --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=mastiff,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.exponential_query_distance_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
done
```

### Query-key gate on exp

Added 2026-11-10. `rd3501a40e020` is the exp baseline matched to the per-order query–key polynomial
gates (`r03be769d2069`, `r227b0ed7c605`, `rc2f9273c49cc`: degrees four, eight, twelve). It copies the exp
query-distance run `r17444ad0f60e` and changes only `attention_forget_gate_conditioning: query_key`:
each pair's rate reads both of its tokens,
`lambda_ti = exp(A_log) softplus(w_alpha . x_t + w_k . x_i + b_dt)`, and every score gains
`(t - i) log alpha_ti = -(t - i) lambda_ti`. This is the polynomials' query–key gate with one gate per
layer and head, since exp has no orders. The key projection `w_k` (`forget_gate_key_kernel`) starts at
zero and takes weight decay, so the run starts exactly as `r17444ad0f60e`; `w_alpha`, `A_log` and
`b_dt` keep FoX's (Gated DeltaNet's) initialization. No softmax counterpart is planned. Question,
comparators and results are in the
[alibi_decay topic](results/pretraining/fox_alibi/alibi_decay/README.md#exp-with-a-query-key-gate).

| Run | Label | Control | Kernel | Parameters (key projection) |
| --- | --- | --- | --- | ---: |
| `rd3501a40e020` | exp-query-key-distance-no-rope | `r183f08346ddc` | unnormalized exp | 198,830,326 (188,160) |

`exponential_query_distance_acceptance` allows only the decay mode, the conditioning, the strips, and
execution locations and labels to differ from the FoX control `r183f08346ddc`. The key projection
(15 layers × 14 heads × 896) must start at exactly zero, and the remaining initial parameters must hash
as the control's pinned fingerprint at seed 42. Before training, acceptance runs
`tests/test_exponential_query_key.py` and `tests/test_exponential_query_distance.py` on CPU and their
2,048-token BF16 strips cases against FP64 on the GPU, `tests/test_forget_gate_attention.py` on both,
and `tests/test_endpoint_decay.py` and `tests/test_blocked_strips.py` on CPU.

Home cluster: **Kennel**. From the isolated `claude/exp-query-key-gate` worktree, after committing the
inputs, submit it on one B300 or H100 SXM on the blocked backend's causal strips, excluding the H100 PCIe node `mastiff` (the strips are too slow there)
and the B200 node `shiba`, on `standard` with 24 hours. The exp query-distance run trains at about
4.8 s per update on an H100 SXM, about 10 h for 7,570 updates; the pilot projects this run's time and
refuses an allocation it would not fit.

```bash
run=rd3501a40e020
sbatch --parsable --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --time=24:00:00 --exclude=mastiff,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch \
  experiments.transformer_pp.exponential_query_distance_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
```

## Per-order cumulative FoX gates

Do independent per-order gates improve cumulative FoX, as they improved query-distance decay? Two
runs copy the no-RoPE FoX + W decay runs and change only `attention_forget_gate_per_order: true`:
`W_ti = sum_r c_r(x_t) s_ti^r exp(L_tr - L_ir)`, where `L_tr = sum_(j<=t) log alpha_jr` and each
order `r = 0..m` has its own gate (`w_alpha`, `A_log`, `b_dt` per layer and head). Each order's
gate starts as a copy of the control's shared draw, so each run starts exactly at its control.
`records create` set the causal strips. The degree-eight control trained on ORCD; its copy reads
Kennel's manifests, which hash identically. A third run takes the series to degree twelve on the
Mosaic kernels ([below](#degree-twelve-on-the-mosaic-kernels)). Question, controls and results are
in the [forget gate topic](results/pretraining/fox_alibi/forget_gate/README.md#per-order-gates).

| Run | Label | Control | Degree | Parameters (added gates) |
| --- | --- | --- | ---: | ---: |
| `r319b83140040` | query-m4-per-order-forget-gate-no-rope-w-decay | `r4a80e28ce0a7` | 4 | 200,339,386 (754,320) |
| `rf8fc9ab2cecc` | query-m8-per-order-forget-gate-no-rope-wdecay | `r9353f554b917` | 8 | 201,848,026 (1,508,640) |
| `r95bfff096cd4` | query-m12-per-order-forget-gate-no-rope-wdecay | `r9353f554b917` at degree 12 (not run) | 12 | 203,356,666 (2,262,960) |

`per_order_cumulative_acceptance` pins each control's recipe by SHA256. It drops the degree-four
control's retired key `attention_coefficient_key_kernel_weight_decay` only if it is `false`. It
allows only per-order gates, their implementation (the strips, or the Mosaic kernels), execution
locations and labels, and manifest copies that hash like the controls'. Every order's gate must
equal the control's shared draw and every other parameter the control's; collapsing the order axes
must recover the control's initialization fingerprint. Acceptance runs
`tests/test_per_order_cumulative.py` on CPU, and its 2,048-token BF16 strips cases at degrees four,
eight and twelve against FP64 on the GPU, before training.

Home cluster: **Kennel**, from the same branch and worktree. Submit each on one B300 or H100 SXM, excluding `mastiff` and `shiba`. Shared FoX trained on the blocked scan at
5.3 s per update at degree four (B300) and 9.8 s at degree eight (ORCD H100), and per-order gates
add one decay factor per order. The degree-four run requests 24 hours, on `standard` or `long`
from the live allowance; the degree-eight run requests 72 hours on `long`, since on an H100 it may
need more than 24 hours. The pilot projects each run's time and refuses an allocation it would not
fit.

```bash
submit() {  # run ID, partition, time limit
  sbatch --parsable --partition="$2" --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time="$3" --exclude=mastiff,collie,samoyed,doodle,terrier,shiba --job-name="$1" \
    --output="experiments/transformer_pp/runs/$1/training.log" \
    --error="experiments/transformer_pp/runs/$1/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.per_order_cumulative_acceptance \
    "experiments/transformer_pp/runs/$1/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
}
submit r319b83140040 '<standard|long>' 24:00:00
submit rf8fc9ab2cecc long 72:00:00
```

### Degree twelve on the Mosaic kernels

`r95bfff096cd4` is the degree-eight run `rf8fc9ab2cecc` at degree twelve, trained on the Mosaic
per-order cumulative kernels (`model.attention_backend: mosaic`; the inert
`attention_blocked_implementation` keeps `strips`). The kernels form each order's decay
`exp(L_tr - L_ir)` inside the causal tiles and round the weights and score gradients once to BF16
for the tensor cores, where the strips keep FP32 weights
([scaffold README](../../scaffolds/transformer/README.md#forget-gate)). No shared-gate run exists at
degree twelve, so the adapter's reference is the degree-eight control's recipe with its degree set
to twelve, built at seed 42 (201,093,706 parameters). Acceptance adds
`tests/test_mosaic_per_order_cumulative.py` on CPU and its H100 cases on the GPU (every output and
gradient against FP64 and the strips), beside the Mosaic query kernels' GPU tests at the run's BF16
weight precision.

The kernels run on H100 alone: B300 refuses them before tracing a kernel, and the adapter refuses
any other GPU type before acceptance starts. The run is complete. It trained in job 243318 on
`standard`, on an H100 PCIe (`mastiff`), at 8.68 s per update (median of its 500-update validation
windows), 18.2 hours for 7,570 updates. The pilot, which measures the update time and refuses an
allocation the run would not fit, measured 7.82 s; the validation record's update benchmark
projected 7.5–7.7 s on PCIe and 5.2 s on SXM
([validation record](../../scaffolds/transformer/validation/README.md#per-order-cumulative-gates-on-mosaic-2026-11-11)).

Home cluster: **Kennel**. Its record holds the launch commit and the partition and node of its
allocation. From the isolated `claude/per-order-cumulative-mosaic` worktree, after committing its
frozen execution set, submit it on `standard` with 24 hours. The exclusions leave both H100 nodes,
`dogo` (SXM) and `mastiff` (PCIe):

```bash
# Slurm grants mastiff's failing H100 to one-GPU jobs first (CLUSTERS.md): add mastiff to --exclude
# unless another job holds that GPU.
run=r95bfff096cd4
sbatch --parsable --partition=standard --time=1-00:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --exclude=akita,shiba,collie,samoyed,doodle,terrier --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.per_order_cumulative_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
```

## Learned input-free gates for static coefficients

The [alibi_decay topic](results/pretraining/fox_alibi/alibi_decay/README.md#learned-input-free-gates-for-static-coefficients)
pretrains the static controls `r4339a245820e` (m = 4) and `r9c69dd7cfc8d` (m = 8) with RoPE
replaced by the input-free query-distance gate (`model.attention_forget_gate_conditioning:
none`, `lambda = exp(A_log) softplus(dt_bias)`): `r0e76396bdee5` and `rc60345dfcff7` with one
gate per layer and head, and `r527a30ff7ed1` and `re253a5f1b03e` with one per layer, head and
order. They train on the Mosaic decay kernels. Home cluster: Kennel. Use one H100 per run on a
24-hour `standard` or `long` allocation; acceptance's pilot measures the update time and stops
before training if the run would not fit. B300 cannot hold the degree-eight per-order gates;
the other runs use H100 too, so that all four train on one GPU type. These jobs have
no scheduling dependencies on each other.

[`static_distance_gate_acceptance`](static_distance_gate_acceptance.py) pins each shared-gate
run's static control by SHA256 and rejects any scientific difference except
`positional_encoding: none` and the gate fields; a per-order run's pinned control is its
shared-gate run, and only `attention_forget_gate_per_order` may differ. At initialization every
parameter other than the gate must equal the control's seed-42 start (state hash), `A_log` and
`dt_bias` must be the query-distance gates' draws (`r3e26412b2811`, `r9320e5cd3071`), and
per-order gates must repeat one draw over the orders, whose collapse recovers the shared-gate
run's start. Acceptance then runs the gate's CPU and GPU tests (`tests/test_input_free_gate.py`
with the Mosaic decay-kernel and per-order qualifications), the full-recipe pilot and the
fresh-process resume.

From the isolated `claude/static-distance-gates` worktree, after committing its frozen
execution set and checking live allowances:

```bash
for run in r0e76396bdee5 r527a30ff7ed1 rc60345dfcff7 re253a5f1b03e; do
  sbatch --parsable --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=akita,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.static_distance_gate_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
done
```

## Per-degree score biases

Added 2026-11-11. Does giving each polynomial order its own signed shift of the score improve the
degree-eight tanh query polynomial? Two trials at the 12-layer width-640 shape test it against the RoPE
query control there, `r95a5691d293f`. Neither beat it, so no reference-shape runs follow. Findings and
diagnostics: [score_biases topic](results/pretraining/scalings/l12_d640/score_biases/README.md).

With `s_ti = Q_t K_i^T / sqrt(d_K)` and the control's coefficient generator `c_r(x_t)` (its factorial
scales unchanged), every order `r = 1..8` reads its own shifted score; order zero is unchanged:

    W(t,i) = c_0(x_t) + sum_(r=1..8) c_r(x_t) (s_ti + beta_r(t,i))^r
    o_t = head_RMSNorm(sum_(i<=t) W(t,i) v_i)

`x_t` is the block's attention input after its RMSNorm. Each layer, head and order has its own shift:

| Mode | `beta_r(t)` | Added arrays | Added parameters |
| --- | --- | --- | ---: |
| static | `b_r` | `b` [12, 10, 8] | 960 |
| query | `b_r + a_r tanh(u_r . x_t)` | `b`, `a` [12, 10, 8]; `u` [12, 10, 8, 640] | 616,320 |

`b` starts at 0, `a` at 1 and `u` at 0, so every shift starts at exactly zero: each trial starts as the
control's function, and the query trial's `u` receives gradients from the first update. Nothing is drawn
for these arrays, so every other initial array is the control's. AdamW decay 0.1 applies to `u` only,
never to `b` or `a`; every other optimizer group, the coefficient-`W` decay and the output RMSNorm are the
control's. The shifts are signed, and so are the coefficients: a positive shifted score does not imply a
positive weight.

| Run | Label | Mode | Parameters | Validation-best PPL (update) | Terminal PPL | vs control |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `r8dc6e147601c` | query-m8-w-decay-l12-d640-score-bias-query | query | 100,294,376 | 18.216 (7,551) | 18.216 | +3.55% |
| `rb4e5457ef2a0` | query-m8-w-decay-l12-d640-score-bias-static | static | 99,679,016 | 17.604 (7,551) | 17.604 | +0.07% |
| `r95a5691d293f` | query-m8-w-decay-l12-d640 (control) | – | 99,678,056 | 17.592 (7,551) | 17.592 | – |

- Recipe: the control's, with `model.attention_score_bias` (`query` or `static`),
  `train.gradient_event_capture: true` (the other capture fields explicit at their defaults), and its
  own labels and paths. Everything else is the control's: 12 layers, 10 heads, width 640, 7,551 updates
  of 128 × 2,048 tokens, warmup 454, seed 42, and its attention settings (`mosaic`; the inert blocked
  field stays `scan`).
- Kernels: the H100 Mosaic row-shift score-bias kernels, which form each shifted power directly inside
  their causal tiles, never by expanding it into powers of `s`
  ([validation record](../../scaffolds/transformer/validation/README.md#score-bias-mosaic-kernels-on-h100-2026-11-11));
  the control trained on B300's Mosaic query-polynomial kernels. The query trial trained on an H100 SXM
  through update 4,000 and an H100 PCIe after; the static trial on an H100 PCIe.
- Acceptance: [`score_bias_acceptance`](score_bias_acceptance.py) pins the control's recipe by SHA256
  and its seed-42 initialization by fingerprint and parameter count, lets only the score bias, the
  capture fields, and execution locations and labels differ from it, requires the biases' exact starts,
  refuses every GPU type but H100, and requires a pilot on the Mosaic backend. On CPU acceptance runs
  `tests/test_score_bias.py`, `tests/test_score_bias_lowering.py`, `tests/test_gradient_events.py` and
  the adapter's tests beside the backbone's checks; on the GPU, at BF16, the seven modules of the
  kernels' H100 qualification (129 cases, none of which skips on an H100).
- Gradient-event capture ([scaffold reference](../../scaffolds/transformer/README.md#gradient-event-capture)):
  update `k > 454` is an event when its pre-clip global gradient norm `g` is finite, at least 20
  earlier norms are known, and `g > max(1, 5 × median)` of the previous (up to) 100 norms. The state the
  update started from is saved at `runs/<run>/checkpoints/gradient_events/<k>/<k-1>/default`; at most
  three are kept (the first event and the two largest later ones), each listed in `record.json` under
  `diagnostic_checkpoints` with its SHA256 and justification. Every event is logged in
  `runs/<run>/gradient_events.jsonl`.
- Diagnostics: at each validation the forward-only JAX reference of the same shifted kernel, on the first
  held-out sequence and without gradients, reports `coefficients.score_biases` in
  `attention_diagnostics`: the bias parameters; per layer, head and order, the shifts' and shifted
  scores' moments, extremes, and negative and near-zero fractions, and each order's term; shifted-score
  histograms on [-16, 16] per layer and order; and the cancellation across orders per layer and head.

Home cluster: **Kennel**. Both trials are complete; each record holds its launch commit, attempts, and
the artifact-root locations of its validation-best checkpoint, kept gradient-event states and log. After
committing the inputs, submit each on one H100, choosing the partition (`standard` or `long`) from the
live allowance:

```bash
# Slurm grants mastiff's failing H100 to one-GPU jobs first (CLUSTERS.md): add mastiff to --exclude
# unless another job holds that GPU.
for run in r8dc6e147601c rb4e5457ef2a0; do
  sbatch --parsable --partition=<standard|long> --time=12:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=akita,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.score_bias_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
done
```

## Score transforms

Added 2026-11-12. With a very negative score the degree-eight query polynomial gives a large weight (odd
orders a large negative one, even orders a large positive one) where `exp` gives about zero and removes the
key. Does evaluating the polynomial at a transformed score fix this and improve the RoPE query polynomial at
the 12-layer width-640 shape, and with softplus at the reference shape ([below](#reference-shape-softplus-run))?
Softplus cleared the topic's 0.5% bar at the 12-layer width-640 shape; abs did not. At the reference shape
softplus fell short of it at degree eight (0.42% below its control, level with exp) and at degree twelve
(0.02% below its control). Question, roles, decision rule, findings and diagnostics:
[score_transforms](results/pretraining/scalings/l12_d640/score_transforms/README.md) at the 12-layer width-640 shape and
[softplus_inputs](results/pretraining/parametrizations/prefactors/softplus_inputs/README.md) at the reference shape.

With `s_ti = Q_t K_i^T / sqrt(d_K)` (after QK RMSNorm, the head scale and RoPE) and the control's
coefficient generator `c_r(x_t)` (factorial scales unchanged), every order reads `z_ti = phi(s_ti)`:

    W(t,i) = sum_(r=0..8) c_r(x_t) z_ti^r
    o_t = head_RMSNorm(sum_(i<=t) W(t,i) v_i)

| Run | Label | `phi(s)` | `b_0` start | Parameters | Validation-best PPL (update) | Terminal PPL | vs control | vs exp |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `r1d342ca6e58c` | query-m8-w-decay-l12-d640-softplus-input | `log(1 + exp(s))` | 0 | 99,678,056 | 17.488 (7,551) | 17.488 | −0.59% | −0.36% |
| `r17a1290cb4ac` | query-m8-w-decay-l12-d640-abs-input | `abs(s)` | 1 (Taylor) | 99,678,056 | 17.941 (7,551) | 17.941 | +1.98% | +2.22% |
| `r95a5691d293f` | query-m8-w-decay-l12-d640 (control) | `s` | 1 (Taylor) | 99,678,056 | 17.592 (7,551) | 17.592 | – | +0.24% |
| `r3e2fa2532c23` | exp-l12-d640 (exp) | – | – | 98,984,696 | 17.550 (7,551) | 17.550 | −0.24% | – |
| `ra3b54e2489f8` | query-m8-dk64-w-decay-softplus-input (reference shape) | `log(1 + exp(s))` | 0 | 200,150,806 | 14.262 (7,500) | 14.265 | −0.42% | +0.04% |
| `r9eb845aae5bb` | query-m12-dk64-w-decay-softplus-input (reference shape, `m = 12`) | `log(1 + exp(s))` | 0 | 200,905,126 | 14.222 (7,500) | 14.226 | −0.02% | −0.24% |

The reference-shape rows compare validation-best perplexity with that shape's controls `r25fffc16c2f3`
(14.323) and, at degree twelve, `r0fceea0627c8` (14.226), and with exp `r6a76e7fbde45` (14.257).

- Softplus goes to 0 as the score falls, so a very negative score gives the weight `c_0(x_t)`. Its run starts
  `c_0` at 0 (`model.attention_coefficient_constant_initial: 0`) and every other `c_r` at `1/r!`, so its
  kernel starts at `sum_(r=1..8) z^r/r!`, the Taylor polynomial of `e^z - 1 = e^s`: about `e^s` for negative
  scores and about `T_8(s) - 1` for large positive ones. `c_0` stays learnable.
- The transforms add no parameter. The softplus run's initialization is the control's except `b_0 = 0` in
  every layer and head; the abs run's is the control's exactly.
- Recipes: the control `r95a5691d293f` (validation-best 17.592) with `model.attention_score_transform`, the
  softplus run's constant start, gradient-event capture on with the default policy (as in the
  [score-bias runs](#per-degree-score-biases)), and the blocked backend's causal strips
  (`model.attention_backend: blocked`, `attention_blocked_implementation: strips`); everything else is the
  control's: 12 layers, 10 heads, width 640, 7,551 updates of 128 × 2,048 tokens, warmup 454, seed 42.
- Kernels: the 12-layer width-640 runs train on the blocked backend's causal strips
  (`attention/score_transform.py`; softplus as `max(s, 0) + log1p(exp(-abs(s)))` in FP32, derivative
  `sigmoid(s)`), plain JAX on B200, B300 or H100. Their control trained on B300's Mosaic query-polynomial
  kernels, which round the weights and score gradients to BF16 for their products, where the strips keep FP32
  values whose products run as TF32: each comparison also crosses this implementation difference. The
  reference-shape run keeps its control's Mosaic kernels ([below](#reference-shape-softplus-run)).
- Diagnostics: at each validation the forward-only scan of the same kernel on the first held-out sequence
  reports `coefficients.score_transform` (raw-score and input moments and extrema, the fraction of raw scores
  below zero, the fraction of causal pairs where the polynomial decreases in `z`, and histograms of `s` and
  `z`), beside the coefficient statistics.
- Acceptance: [`score_transform_acceptance`](score_transform_acceptance.py) pins each control's recipe by SHA256
  and its seed-42 initialization by fingerprint and count, and selects the control by the recipe's depth and
  width; here `r95a5691d293f` (`72d75524`). It requires softplus with the zero start or abs with the Taylor
  start, the strips, and capture on with the default policy; with the transform fields set to the control's,
  the backend fields to `mosaic` and `scan`, and the capture fields and execution locations and labels removed,
  the recipe must equal the control's. At initialization the parameters must be the control's count and, with
  `b_0` restored to the control's 1, its fingerprint, with `b_0` exactly 0 in every layer and head of the
  softplus run. It refuses every GPU type but B200, B300 and H100 for these runs before acceptance starts, and
  the pilot must resolve the blocked backend. On CPU acceptance runs
  `tests/test_score_transform.py`, `tests/test_blocked_strips.py`, `tests/test_gradient_events.py` and the
  adapter's tests beside the backbone's checks; on the GPU, `tests/test_score_transform_strips.py` (each
  transform at production precision, degree eight, 2,048 tokens, against host FP64) and the strips'
  score-bias qualification `tests/test_score_bias_strips.py`, nothing else. A skipped test fails acceptance.

Home cluster: **Kennel**. Both runs are complete, each trained on one H100 PCIe; each record holds its launch
commit, attempts, and the artifact-root locations of its validation-best checkpoint, kept gradient-event
states and log. One GPU per run; the two jobs have no scheduling dependency.

**GPU qualification and time limit.** The strips' GPU stage, each recipe's 20-update pilot and acceptance's
fresh-process resume passed on H100 PCIe
([validation record](../../scaffolds/transformer/validation/README.md#score-transforms-on-the-causal-strips-2026-11-12));
the pilots project 7.3–7.5 hours for 7,551 updates, with allocator peaks of 22.9 and 23.6 GiB.

The default allocator share (59.4 GiB on an H100) holds either run. The H100 PCIe is the slowest GPU type these
runs may receive, so each limit is the slowest projection plus two hours, rounded up: 7.5 + 2 gives 10 hours,
within `standard`'s 24. Acceptance projects again on the granted GPU and refuses the allocation if that
projection exceeds the limit less two hours: 8 hours, about 3.58 s per update. Submit both from the isolated
`claude/score-transforms` worktree after committing the frozen execution set; the launcher runs B200 and B300
allocations in the CUDA 13 environment:

```bash
# Slurm grants mastiff's failing H100 to one-GPU jobs first (CLUSTERS.md): drop mastiff from --exclude only
# while another job holds that GPU.
for run in r1d342ca6e58c r17a1290cb4ac; do
  sbatch --parsable --partition=standard --time=10:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=mastiff,collie,samoyed,doodle,terrier --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.score_transform_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300,H100
done
```

### Reference shape: softplus run

Added 2026-11-12 at the user's request: the softplus variant at the reference shape, against the RoPE query
control `r25fffc16c2f3` (validation-best 14.323; exp `r6a76e7fbde45` 14.257, fixed Taylor at degree eight
`ra7ee8a4b2544` 14.218).

- Recipe: the control's (15 layers, 14 heads, width 896, `d_K = 64`, 7,570 updates of 256 × 2,048 tokens,
  warmup 455, seed 42) with `model.attention_score_transform: softplus`,
  `model.attention_coefficient_constant_initial: 0` and gradient-event capture on with the default policy;
  it keeps the control's `attention_backend: mosaic`. 200,150,806 parameters; every initial array is the
  control's but `b_0 = 0` in every layer and head.
- Kernels: the Mosaic transformed query-polynomial kernels
  (`mosaic.api.transformed_query_polynomial_attention`, family `query_softplus`), the control's query kernels
  with `softplus(s)` evaluated in their causal tiles from `ex2`/`lg2.approx` and `dS = dP p'(z) sigmoid(s)`,
  with the control's BF16 weight products; a causal score that overflows to `-inf` makes its row NaN, as in the
  query kernels and the blocked reference. Backend selection and the kernels' entry point admit them on H100
  alone (no Blackwell GPU has run them), so the run and its evaluations need an H100. On the blocked strips this
  shape would take 23–30 hours on an H100 PCIe. Diagnostics as above, from the blocked scan of the same kernel.
- Acceptance: the adapter pins `r25fffc16c2f3` (recipe SHA256 `ffa72e4d`, seed-42 fingerprint `bacacd7e`,
  200,150,806 parameters) and requires the recipe to equal it but for the transform, the zero start, capture,
  and execution locations and labels, with the control's `mosaic` and `scan`. It refuses every GPU type but
  H100 before acceptance starts, and the pilot must resolve the Mosaic backend. On CPU acceptance runs
  `tests/test_score_transform.py`, `tests/test_score_transform_lowering.py`, `tests/test_gradient_events.py`
  and the adapter's tests beside the backbone's checks; on the GPU, `tests/test_mosaic_score_transform.py`
  beside the query kernels' own Mosaic cases (`tests/test_mosaic_query.py`, `tests/test_mosaic_repeatability.py`
  and the tanh query modules the control's acceptance ran), at BF16. A skipped test fails acceptance.

Home cluster: **Kennel**. The run is complete, trained on one H100 PCIe; its record holds its launch commit,
attempt, and the artifact-root locations of its validation-best checkpoint, kept gradient-event state and log.

**GPU qualification and time limit.** Two jobs on one H100 PCIe of `mastiff` qualified the kernels and timed
the run (jobs 244010 and 244157, commits `fe0c2a97` and `261dfa47`, one frozen execution set;
[validation record](../../scaffolds/transformer/validation/README.md#score-transforms-on-the-mosaic-query-polynomial-kernels-2026-11-12)):
acceptance's GPU stage for this run passed (116 cases, none skipped; the transformed kernels within 2.8e-3
relative L2 of FP64 and of the strips, the coefficient gradients within 1.1e-6 per order), the transform module
passed again at both weight precisions (96 cases), and the query family's Mosaic GPU modules passed (187 cases).
Acceptance's 20-update pilot (its own worker, with validation, diagnostics and a checkpoint) had finite losses and
valid diagnostics, and acceptance's resume passed its audit. Job 244157 piloted the run and its control on the
same GPU (job 244010's pilot of the run there: 3.71 s per update, 8.26 hours):

| Recipe | s/update, H100 PCIe | Projected hours (7,570 updates), H100 PCIe | H100 SXM estimate, hours | Allocator peak GiB |
| --- | ---: | ---: | ---: | ---: |
| `ra3b54e2489f8` | 3.72 (3.63–3.74) | 8.27 | 5.7–5.8 | 30.3 |
| control `r25fffc16c2f3` | 3.41 (3.35–3.45) | 7.63 | – | 30.3 |

Softplus adds 0.30 s per update (8.9%), its kernels' extra time over the query kernels' 240 calls per update.
The H100 SXM figure is an estimate: it scales the control recipe's update on an H100 SXM in production (2.32 s for
`ra15cbb16beb7`, the same update at 2.5 times the budget; 2.28 s for the even-order `r698f9a157a94` on `dogo`) by
that ratio. The default allocator share (59.4 GiB on an H100) holds the run. The H100 PCIe is the slower GPU type
the run may receive, so the limit is its projection plus two hours, rounded up: 11 hours, within `standard`'s 24
(an SXM alone would need 8); acceptance projects again on the granted GPU and refuses the allocation if that
projection exceeds 9 hours. No Blackwell GPU has run the transformed kernels, so the run trains on H100 alone.
The run's frozen execution set (`e185c0c5`) differs from the jobs' in softplus's input at `-inf` (the same for
every finite score), the H100-only admission (backend selection and the kernels' entry point), tests and
documentation; acceptance's GPU stage at launch, which ran the transform module's 50 BF16 cases (among them an
overflowing score) with the query kernels' modules, passed on the run's H100 PCIe.
Submit it from the isolated `claude/score-transforms-mosaic` worktree after committing the frozen execution set:

```bash
# H100 only. Slurm grants mastiff's failing H100 to one-GPU jobs first (CLUSTERS.md): drop mastiff from
# --exclude only while another job holds that GPU.
run=ra3b54e2489f8
sbatch --parsable --partition=standard --time=11:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --exclude=akita,shiba,mastiff,collie,samoyed,doodle,terrier --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.score_transform_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
```

### Reference shape: softplus at degree twelve

Added 2026-11-12 at the user's request: `r9eb845aae5bb` (`query-m12-dk64-w-decay-softplus-input`), the softplus
run at degree twelve, against the RoPE query control at that degree, `r0fceea0627c8` (validation-best 14.226;
exp 14.257, fixed Taylor at degree twelve 14.309, sum of squares at degree twelve 14.165). It reached
validation-best 14.222 at update 7,500 (terminal 14.226), 0.02% below its control, short of the 0.5% bar
(14.155); results in [softplus_inputs](results/pretraining/parametrizations/prefactors/softplus_inputs/README.md).

- Recipe: `ra3b54e2489f8`'s with `attention_degree: 12`, so the control's with the transform, the zero
  constant start and gradient-event capture. 200,905,126 parameters; every initial array is the control's but
  `b_0 = 0`.
- Acceptance: [`score_transform_acceptance`](score_transform_acceptance.py) selects the control by depth,
  width, degree and update count and pins `r0fceea0627c8` (recipe SHA256 `785e3530`, seed-42 fingerprint
  `9ece0056`, 200,905,126 parameters); otherwise as for the degree-eight run. The transformed kernels' GPU
  module covers degree twelve, and the kernels run on H100 alone.
- Time limit: 13 hours, the degree-eight run's 8.3 hours on an H100 PCIe with room for the larger degree, plus
  acceptance's two-hour reserve. It was submitted to take the degree-eight run's H100 when that job ends:

```bash
run=r9eb845aae5bb
sbatch --parsable --partition=standard --time=13:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --exclude=akita,shiba,dogo,collie,samoyed,doodle,terrier --dependency=afterany:<the degree-eight job> \
  --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.score_transform_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
```

Home cluster: **Kennel**. The run is complete, trained on one H100 PCIe; its record holds its launch commit,
attempt, and the artifact-root locations of its validation-best checkpoint, kept gradient-event states and log.

## Coefficient forms and the degree-twelve Taylor control

Eight runs on the two lines closest to beating their matched exp baselines: RoPE query coefficients
and the per-order query–key gate. Each is its partner's recipe with the named change, one seed, at
the reference shape and 1× budget. Home cluster: **Kennel**; branch `claude/poly-two-lines` unless a
launch command below names another.

| Run | Label | Partner | Change | GPU |
| --- | --- | --- | --- | --- |
| `ra0f402ff6758` | `static-m4-per-order-query-key-gate-nope` | `r03be769d2069` | learned static coefficients | H100 SXM, then H100 PCIe from update 800 |
| `r2e25140c75db` | `static-m8-per-order-query-key-gate-nope` | `r227b0ed7c605` | learned static coefficients | H100 SXM, then H100 PCIe from update 5,000 |
| `rb2b70dae4d21` | `fixed-m12-head-scale` | `ra7ee8a4b2544` | degree 12 | B300, then H100 PCIe from update 1,500 |
| `reeefbcc19abf` | `query-m8-sum-of-squares-w-decay` | `r25fffc16c2f3` | sum-of-squares coefficients | H100 PCIe |
| `r3d52b7ab43d1` | `query-m12-sum-of-squares-w-decay` | `r0fceea0627c8` | sum-of-squares coefficients | H100 PCIe |
| `rdfc61c988309` | `query-m16-sum-of-squares-w-decay-blocked` | `r3d52b7ab43d1` | degree 16 on the blocked backend's strips (Mosaic stops at 12) | H100 PCIe |
| `r016b914d927a` | `query-m4-sum-of-squares-w-decay` | `rca97cc9db8f2` | sum-of-squares coefficients | H100 SXM |
| `r6adefb42f443` | `query-m8-hermite-start-w-decay` | `r25fffc16c2f3` | Hermite start | B300, then H100 PCIe from update 1,500 |

- **Static under the query–key gate:** $c_r = b_r / r!$ per layer and head, with the partner's
  per-order gates $D_r$. Only the gate reads the tokens; the coefficients are broadcast to the
  query-coefficient decay kernels.
- **Sum of squares:** $p(s) = q_1(s)^2 + q_2(s)^2$ with factors $q_k(x_t) = f_k (1 + g_k(x_t)) / 2$,
  where $g_k = b_k + a_k \tanh(w_k \cdot x_t)$ and $f$ are the Taylor square factors of
  `attention/nonnegative_polynomial.py`. At $b = 1$, $a = 0$ it is $T_8$; the $(1 + g)/2$ keeps a step in
  $g$ at the direct form's first-order effect on the polynomial. The factors are expanded per query
  to $c_r(x_t)$ for the unchanged Mosaic query kernel, so the parameter count equals the partner's.
- **Hermite start:** $b_r$ starts at $r!\,c_r$ for the truncated Hermite expansion
  $e^{1/2}\sum_{n \le 8} \mathrm{He}_n(s) / n!$, the fixed Hermite run `ra040de24096c`'s coefficients.

`coefficient_forms_acceptance` pins each partner recipe and rejects unrelated changes; the fixed Taylor
run uses the shared adapter. The sum-of-squares run launches from `claude/poly-two-lines-sos`, whose
diagnostics treat the expanded sum-of-squares kernels as signed: values near a double root of
$q_1^2 + q_2^2$ round to either sign. The degree-eight and degree-twelve query-coefficient controls ran on
B300, so these request B300 (the degree-four control ran on H100 SXM); the per-order query–key kernels
above degree six fit only H100.

From the worktree root, after committing the frozen inputs:

```bash
for run in ra0f402ff6758 r2e25140c75db; do  # H100 on dogo (mastiff is PCIe, too slow for degree 8)
  sbatch --parsable --partition=standard,long --gres=gpu:h100:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --exclude=mastiff,akita,collie,samoyed,doodle,terrier,shiba --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.coefficient_forms_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
done
submit() {  # run, adapter
  sbatch --parsable --partition=standard,long --gres=gpu:b300:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --job-name="$1" \
    --output="experiments/transformer_pp/runs/$1/training.log" \
    --error="experiments/transformer_pp/runs/$1/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$2" \
    "experiments/transformer_pp/runs/$1/config.yaml" "$(git rev-parse HEAD)" 1 B300
}
submit rb2b70dae4d21 acceptance
submit reeefbcc19abf coefficient_forms_acceptance  # from claude/poly-two-lines-sos
# Degree twelve, from claude/poly-two-lines-sos, on long with --gres=gpu:1 and GPU types B300,H100:
# submit r3d52b7ab43d1 coefficient_forms_acceptance
# Degree sixteen, from claude/poly-sos-m16, the same way with --time=48:00:00:
# submit rdfc61c988309 coefficient_forms_acceptance
submit r6adefb42f443 coefficient_forms_acceptance
```

The degree-four run is complete, trained on one H100 SXM; its record holds its launch commit, attempt, and the
artifact-root locations of its validation-best checkpoint and log. Its results are in the
[sum_of_squares topic](results/pretraining/parametrizations/prefactors/sum_of_squares/README.md). Its launch command, from `claude/sos-m4`
on `long` with a 16-hour limit (degree-four query runs on an H100 PCIe have taken 7.6–10.3 hours, up to 26%
above their pilots' projections):

```bash
run=r016b914d927a
sbatch --parsable --partition=long --time=16:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --exclude=collie,samoyed,doodle,terrier,shiba --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.coefficient_forms_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" 4b91a7a722f82218d462ff9e03f8223a22b32f1e 1 B300,H100
```

## The 12-layer width-640 shape at the reference token count

Added 2026-11-12 at the user's request. Fifteen runs train the 12-layer width-640 shape on the reference
shape's token count, twice the shape's 1x budget, at degrees eight and twelve. All fifteen are complete: FoX
query at degree eight (validation-best 15.314) and FoX exp (15.320) lead, 2.90% and 2.87% below exp (15.772);
the ten RoPE polynomials lie within −0.36% to +0.07% of exp and softmax is 2.66% above it; the thirteen with a
reference-shape counterpart stay 10.1–12.4% above it at the same tokens. Question, comparisons, results and
limits: the [budgets collection](results/pretraining/scalings/l12_d640/budgets/README.md).

- Recipes: each 1x run at the shape derived with `derive_recipe.py --budget 2` and allocated with
  `scaffolds.records create`: 15,103 updates, warmup 908, validation every 200 updates through 3,000 and every
  1,000 after; batch, learning rate, seed and data order unchanged. Where the 1x run has another degree, only
  `attention_degree` changes. The softplus and sum-of-squares runs are the 2x query runs with their
  reference-shape counterparts' changes. The forget-gate runs use the causal strips, the blocked
  implementation for new runs.
- Sources: query `r95a5691d293f`, static `r94e0f2b8cff9`, fixed Taylor `r2c432bd3a2a4`, FoX query
  `r3d14b598d88f`, exp `r3e2fa2532c23`, softmax `rf81c96f76a1d`, FoX exp `ra5dfd978d3bd`:

```bash
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.derive_recipe \
  --partner <1x run> --budget 2 --output /tmp/<label>.yaml
```

- Acceptance: the shared adapter for query, static, fixed Taylor, exp, softmax and the forget-gate runs.
  [`score_transform_acceptance`](score_transform_acceptance.py) covers the softplus runs and pins the 2x query
  runs `r3759b2a57a54` and `r0f6d929e5992` as their controls (recipe SHA256, seed-42 fingerprint, parameter
  count). [`coefficient_forms_acceptance`](coefficient_forms_acceptance.py) covers the sum-of-squares runs,
  with the same 2x query runs as partners.
- Kernels and GPUs: Mosaic for the polynomials (the softplus runs' transformed kernels on H100 alone), fused
  Triton for exp, cuDNN for softmax, the causal strips for the forget-gate runs. Each run requests one B300 or
  H100 (the softplus runs H100 alone) and depends on no other run; all fifteen trained on H100s, listed with
  their resumptions in the topic's Limits.
- Time limits: 12 hours for the Mosaic, exp and softmax runs, 24 for FoX exp and 36 for FoX query. These are
  the 1x runs' speeds doubled, with room for an H100 PCIe and degree twelve. Acceptance projects again on the
  granted GPU and refuses an allocation whose projection exceeds the limit less two hours.

Home cluster: **Kennel**. All fifteen runs are complete; each record holds its launch commit, attempts, and the
artifact-root locations of its validation-best checkpoint, kept gradient-event states (the softplus runs) and
log. Branch `claude/l12-d640-reference-tokens`: `claude/score-transforms-mosaic` (the transformed kernels) with
`main` and `claude/poly-two-lines-sos` (the sum-of-squares form) merged. The runs were submitted on `long` from
the worktree root after the frozen execution set was committed:

```bash
submit() {  # partition, time, adapter, GPU types, excluded nodes, run
  sbatch --parsable --partition="$1" --time="$2" --gres=gpu:1 --cpus-per-task=16 --mem=128G --exclude="$5" \
    --job-name="$6" --output="experiments/transformer_pp/runs/$6/training.log" \
    --error="experiments/transformer_pp/runs/$6/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$3" \
    "experiments/transformer_pp/runs/$6/config.yaml" "$(git rev-parse HEAD)" 1 "$4"
}
ANY=collie,samoyed,doodle,terrier,shiba
for run in rbf05f7baab5e r656e8e652b72; do submit long 36:00:00 acceptance B300,H100 $ANY $run; done
submit long 24:00:00 acceptance B300,H100 $ANY re634d82ee479
for run in r3759b2a57a54 r0f6d929e5992 rd920368a922e r3bb5b8bd5c6a rd77db79142e6 rffab7c4eeac5 \
           r3cca4c13edab r84f325593209; do
  submit long 12:00:00 acceptance B300,H100 $ANY $run
done
for run in rc6a7e50d27e1 r53d5bbcac16f; do submit long 12:00:00 score_transform_acceptance H100 akita,$ANY $run; done
for run in rccd2cb5e8bab r08be7093202a; do
  submit long 12:00:00 coefficient_forms_acceptance B300,H100 $ANY $run
done
```

## The 12-layer width-640 shape at four times its 1x budget

Added 2026-11-15 at the user's request. Seven runs train the 12-layer width-640 shape at four times its 1x budget:
the degree-twelve query, static, fixed Taylor, softplus input and sum-of-squares runs of the
[2x set](#the-12-layer-width-640-shape-at-the-reference-token-count), and exp and softmax. All seven are complete:
sum of squares (validation-best 14.573) and softplus input (14.581) are 0.22% and 0.16% below exp (14.605), query
ties it (+0.01%), static and fixed Taylor are 0.13% above it, and softmax 3.34%; against exp each polynomial is
0.09–0.19 percentage points worse than at 2x. Runs, results and limits: the
[budgets collection](results/pretraining/scalings/l12_d640/budgets/README.md#four-times-the-budget). The sum-of-squares
and fixed Taylor runs, `r775f6499974f` and `rf1fad040d27d`, take head RMSNorm's max-abs prescale and are launched
with the [max-abs runs](#max-abs-alibi-exp-and-12-layer-width-640-4x-runs); the launch below covers the other five.

- Recipes: each 2x run derived with `derive_recipe.py --budget 4` and allocated with `scaffolds.records create`:
  30,205 updates of 128 × 2,048 tokens (7.92B prediction tokens), warmup 1,815, validation every 400 updates
  through 6,000 and every 2,000 after; batch, learning rate, seed and data order unchanged. Beyond these,
  execution paths and labels, each recipe writes `attention_coefficient_input_normalization: none`, the scaffold
  default its 2x run loads with.
- Sources: query `r0f6d929e5992`, static `r84f325593209`, fixed Taylor `rffab7c4eeac5`, softplus input
  `r53d5bbcac16f`, sum of squares `r08be7093202a`, exp `rd920368a922e`, softmax `r3bb5b8bd5c6a`:

```bash
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.derive_recipe \
  --partner <2x run> --budget 4 --output /tmp/<label>.yaml
```

- Acceptance: the shared adapter for query, static, fixed Taylor, exp and softmax.
  [`score_transform_acceptance`](score_transform_acceptance.py) covers the softplus run and pins the 4x query run
  `r2f41d054e944` as its control (recipe SHA256 `b6005163`, seed-42 fingerprint `c8a7ed88`, 99,986,216
  parameters; initialization does not depend on the budget, so fingerprint and count are the 2x control's).
  [`coefficient_forms_acceptance`](coefficient_forms_acceptance.py) covers the sum-of-squares run, with the same
  4x query run as partner.
- Kernels and GPUs: as at 2x. Mosaic for the polynomials (the softplus run's transformed kernels on H100 alone),
  fused Triton for exp, cuDNN for softmax. Each run requests one B300 or H100 (the softplus run an H100 alone)
  and depends on no other run. The H100 PCIe node `mastiff` is excluded: its failing H100 is not verified reset
  (CLUSTERS.md). The H100s are thus `dogo`'s H100 SXM. The five launched here finished on `dogo`, two of them
  after starting on `akita`'s B300; the budgets collection's [4x limits](results/pretraining/scalings/l12_d640/budgets/README.md#4x-limits) list each
  run's GPUs and resumptions.
- Time limits: the projection on the slowest eligible GPU, the H100 SXM, plus acceptance's two-hour reserve,
  rounded up with room. A projection is a 2x run's wall time per update, validation included, over 30,205
  updates: measured where the 2x run trained on `dogo`, otherwise its time on `mastiff` divided by the
  PCIe-to-SXM ratios of training time per update in the 2x runs that trained on both (1.43–1.77, on Mosaic).

  | Run | H100 SXM projection, hours | Limit, hours |
  | --- | ---: | ---: |
  | query | 5.6–7.0, estimated | 10 |
  | static | 6.3 | 10 |
  | softplus input | 8.6 | 13 |
  | exp | 5.0–6.2, estimated | 10 |
  | softmax | 3.9–4.8, estimated | 8 |

  No 2x run trained on a B300 (the `akita` attempts were preempted during acceptance). Over 30,205 updates the
  1x runs' wall time per update on `akita` gives 4.0–6.7 hours (query at `m = 8`, static at `m = 4`, exp,
  softmax). Acceptance projects again on the granted GPU and refuses an allocation whose projection exceeds the
  limit less two hours.

Home cluster: **Kennel**. All five runs are complete; each record holds its launch commit, attempts, and the
artifact-root locations of its validation-best checkpoint, kept gradient-event states (the softplus run) and
log. Branch `claude/l12-d640-4x`. The runs were submitted on `long` from the worktree root after the frozen
execution set was committed. Four jobs whose start or restart failed at JAX initialization on a `dogo` H100
(`CUDA_ERROR_UNKNOWN`; CLUSTERS.md) were resubmitted under new job IDs: query 2424, exp 2426 and softmax 2427 with
their commands below, and static 2883 with `akita` also excluded (the last line). After the preemptions on
`akita`, `akita` was added to the queued jobs' excluded nodes. Each record lists its jobs and attempts.

```bash
submit() {  # partition, time, adapter, GPU types, excluded nodes, run
  sbatch --parsable --partition="${1:?standard or long}" --time="$2" --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude="$5" --job-name="$6" --output="experiments/transformer_pp/runs/$6/training.log" \
    --error="experiments/transformer_pp/runs/$6/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$3" \
    "experiments/transformer_pp/runs/$6/config.yaml" "$(git rev-parse HEAD)" 1 "$4"
}
EXCL=collie,samoyed,doodle,terrier,shiba,mastiff
submit long 13:00:00 score_transform_acceptance H100 akita,$EXCL rb74e8b994b74   # softplus input
submit long 10:00:00 acceptance B300,H100 $EXCL r2f41d054e944                    # query
submit long 10:00:00 acceptance B300,H100 $EXCL r0f8122dd8439                    # static
submit long 10:00:00 acceptance B300,H100 $EXCL r333444bd4304                    # exp
submit long 8:00:00 acceptance B300,H100 $EXCL r93df1e48c8fd                     # softmax
submit long 10:00:00 acceptance B300,H100 akita,$EXCL r0f8122dd8439              # static, job 2883
```

## Calibration-mean coefficient evaluation

The [Input dependence result](results/diagnostics/input_dependence/calibration_mean/README.md)
evaluates three frozen update-7,500 checkpoints on Kennel. The evaluation runs for Query
(`r50200ac83292`) and SoS (`r850466844aff`) used one B300 each. Softplus-prefactor SoS
(`r2384d21a3134`) used one B200. Their recipes identify the parent checkpoints and
validation manifest. Their records give the executed source commits and verified log locations.

The evaluator averages expanded coefficients on the first 64 validation sequences and
scores the native and fixed-mean polynomials on the next 256. For an independently
registered repetition, submit from its worktree with the GPU type of the parent evaluation:

```bash
study=experiments/transformer_pp
sbatch --partition=standard --gres="gpu:${gpu_type:?b200 or b300}:1" --cpus-per-task=8 \
  --mem=64G --time=03:00:00 --output="$study/runs/${run_id:?registered run ID}/training.log" \
  "$study/evaluate_calibration_mean.sbatch" "$PWD" "$(git rev-parse HEAD)" "$run_id"
```

### Matched validation rows for the calibration-mean evaluation

These three forward-only runs use the original Query, raw SoS and softplus-prefactored SoS checkpoints. Each restores update 7,500, computes the all-layer mean polynomials on validation rows 0–63, and scores rows 64–4,863 with native and fixed coefficients. The static reset provides per-sequence losses for the same rows. See the [matched comparison](results/diagnostics/input_dependence/matched_calibration_mean/README.md).

Submit one H100 per evaluation on Kennel, from this experiment's frozen worktree. Use the run IDs in the matched comparison's selection.

```bash
study=experiments/transformer_pp
sbatch --partition=standard,long --gres=gpu:h100:1 --nodelist=dogo \
  --cpus-per-task=8 --mem=64G --time=03:00:00 --export=ALL,LD_LIBRARY_PATH= \
  --job-name="$run_id" --output="$study/runs/$run_id/training.log" \
  "$study/evaluate_calibration_mean.sbatch" "$PWD" "$(git rev-parse HEAD)" "$run_id"
```

## Regular-query coefficient activation diagnostic

`r1ac137c4f1ce` is a forward-only Kennel diagnostic of the regular query degree-eight
(`r25fffc16c2f3`) and degree-twelve (`r0fceea0627c8`) validation-best checkpoints at
step 7,500. It uses the first held-out 2,048-token input and layer 8, head 1 to
measure pre-attention RMSNorm activations, coefficient projection-vector norms,
their dot products, and tanh saturation. It preserves each parent's native Mosaic
forward pass and restores parameters only. The frozen config pins the parent
recipes, checkpoints, data identity, and saved coefficient measurements.

The [diagnostic record](results/diagnostics/learning_dynamics/query_parameter_dynamics/README.md)
contains the findings and regeneration commands. From the isolated diagnostic
worktree, after committing its execution inputs:

```bash
run=r1ac137c4f1ce
sbatch --parsable --partition=debug --qos=debug --nodelist=shiba --gres=gpu:b200:1 \
  --cpus-per-task=8 --mem=64G --time=00:30:00 --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  experiments/transformer_pp/diagnose_query_activations.sbatch "$PWD" "$(git rev-parse HEAD)" "$run"
```

The launcher selects the worktree's locked CUDA 13 environment on B200 and gates
inference on six native query-kernel parity checks, including degrees 8 and 12
at key width 64 and degree 12 at the 2,048-token context. This qualifies the
forward diagnostic's allocation; it does not establish full training qualification.

## SoS coefficient activation diagnostic

`rc3dfb9569345` replays the SoS degree-eight (`reeefbcc19abf`) and degree-twelve
(`r3d52b7ab43d1`) retained checkpoints at update 7,500 on Kennel. It uses the same
first held-out sequence and layer 8, head 1 as regular-query probe `r1ac137c4f1ce`.
The native Mosaic forward is preserved. The capture measures the factor generators
`g_j = b_j + a_j tanh(W_j^T x)` before expansion into polynomial coefficients;
raw parameters are checked against the saved training diagnostics. Historical
expanded-coefficient moments are not compared with factor-generator moments.
The [SoS exploration](results/pretraining/parametrizations/prefactors/sum_of_squares/README.md) owns this comparison.

From its isolated worktree after committing the execution inputs:

```bash
run=rc3dfb9569345
sbatch --parsable --partition=debug --qos=debug --nodelist=shiba --gres=gpu:b200:1 \
  --cpus-per-task=8 --mem=64G --time=00:30:00 --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  experiments/transformer_pp/diagnose_query_activations.sbatch "$PWD" "$(git rev-parse HEAD)" "$run"
```

The launch uses the worktree's locked CUDA 13 environment, first verifies six
native query-kernel parity cases, and then restores parameters without optimizer
state. A two-layer CPU capture check with nonzero amplitudes and nonuniform RMSNorm
gains produces exactly the unchanged forward loss for direct and SoS coefficients.
The run recipe pins the two parents, checkpoints, data, and reference measurements.

## Softplus-prefactor SoS activation diagnostic

`rfadcac37b6d0` replays the retained update-7,500 checkpoints of
`r841f35a24241` and `rf637de9b65b1` on Kennel, using the same first held-out
2,048-token sequence and layer 8, head 1 as the preceding probes. The weight
is `u h(u)`, where `u = softplus(s)` and `h` is a query-conditioned SoS core
of degree 8 or 12 (total degree 9 or 13). The probe captures the factor
generators before expansion and checks the raw parameters against training
measurements. Parent parameters remain unchanged; there are no optimizer updates.
The [coefficient-input exploration](results/pretraining/parametrizations/activations/coefficient_input_norm/README.md)
owns the saturation figure and its explicit selections.

From the isolated worktree after committing its execution inputs:

```bash
run=rfadcac37b6d0
sbatch --parsable --partition=debug --qos=debug --gres=gpu:1 \
  --exclude=akita,collie,doodle,mastiff,samoyed,terrier --cpus-per-task=8 --mem=64G \
  --time=00:30:00 --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  experiments/transformer_pp/diagnose_softplus_sos_activations.sbatch "$PWD" "$(git rev-parse HEAD)" "$run"
```

The launcher qualifies both transformed SoS kernels, including their 2,048-token
production shapes, against direct FP64 square evaluation before native checkpoint
inference. A separate CPU capture check verifies unchanged forward loss at both
core degrees with nonzero amplitudes and nonuniform RMSNorm gains.

## Coefficient-input L2 experiment

Four completed Kennel runs test unit-L2 normalization only between the gain-applied
pre-attention RMSNorm activation and the coefficient projection. The completed
m=8 and m=12 runs use the 15-layer width-896 shape with RoPE,
canonical QK RMSNorm/head scales, native Mosaic, per-head output RMSNorm,
seed 42, W decay 0.1, and each control's complete initialization/optimizer/data
recipe. W remains trainable without normalization; a and b retain no decay.
The [exploration](results/pretraining/parametrizations/activations/coefficient_input_norm/README.md) owns the
explicit run/control selection, completed m=8/m=12 findings, and open question.

The m=12 query run `r7e34dec9dbd5` is paired with `r0fceea0627c8`; the m=12 SoS
run `r6b17c3463a60` is paired with `r3d52b7ab43d1`. Each has 200,905,126 parameters,
7,570 updates, global batch 256, and 2,048 prediction tokens per sequence.

`coefficient_l2_acceptance` pins each degree/form's partner recipe and rejects any
scientific change beyond `attention_coefficient_input_normalization: l2` for the
original L2 comparison. The raw-input comparison below instead pins the completed
post-RMSNorm L2 control and permits only the input-source change. It checks
the complete initial parameter count/hash, softmax-backbone initialization, CPU
normalization and branch-isolation checks, composed Mosaic forward/gradient parity,
the full-shape 20-update pilot, and fresh-process optimizer/data resume. Only then
does the standard launcher start production.

The completed m=12 executions used source commit
`e29b20a8c1da59b2969a4854892c531d3b494229` in their isolated worktree. The exact
launch commands are below. For a fresh replication, allocate new run IDs and
freeze their recipes in a new worktree; do not retrain a completed run ID.

```bash
for run in r7e34dec9dbd5 r6b17c3463a60; do
  sbatch --parsable --partition=standard --nodelist=akita --gres=gpu:b300:1 \
    --cpus-per-task=16 --mem=128G --time=24:00:00 --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.coefficient_l2_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300
done
```

Each run has one GPU and no dependency on the other. Allocation/runtime choices
are recorded separately from the frozen recipes. Keep the worktree while either
job can run or requeue.

### Raw-input L2 at degree twelve

The completed query run `r1f30febd7de5` and SoS query run `r2bf71d7b4831` use
`attention_coefficient_input_source: pre_rmsnorm`, retaining input normalization
`l2`. They are paired with completed post-RMSNorm L2 controls `r7e34dec9dbd5`
and `r6b17c3463a60`, respectively. The coefficient generator reads the raw residual
before attention RMSNorm, normalized to unit L2; Q/K/V retain the learned RMSNorm
path. Both use the same 15-layer width-896 shape, degree twelve, RoPE, W decay,
seed, initial parameters, optimizer, data, and 7,570-update budget as their controls.
Both completed all 7,570 updates and selected their best checkpoint at update
7,500. The exploration above owns the best/terminal comparisons, saturation and
gradient findings, and open question.

The completed independent one-B300 allocations used source commit
`b75d546a07aa8aedb21c0efe970d8dcedffb5eed` and the commands below. For a fresh
replication, allocate new run IDs and freeze their recipes in a new worktree;
do not retrain these completed run IDs.

```bash
for run in r1f30febd7de5 r2bf71d7b4831; do
  sbatch --parsable --partition=standard --nodelist=akita --gres=gpu:b300:1 \
    --cpus-per-task=16 --mem=128G --time=24:00:00 --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.coefficient_l2_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300
done
```

Acceptance requires raw-source branch isolation, independent reference gradients
through both input paths, native Mosaic composition, identical initial parameter
hashes, and each run's full-shape pilot and fresh-process resume.

### Raw-input L2 for softplus-times-SoS

Two runs completed on Kennel: `r35805940a380` (job 3796) uses the
degree-eight SoS core of `r841f35a24241`, and `r5198d688e9d4` (job 3797) uses the
degree-twelve core of `rf637de9b65b1`. Both retain `w(s) = u h(u)`, where
`u = softplus(s)` and `h` is the SoS core; total degrees are nine and thirteen.
Their only scientific changes are coefficient-input normalization `l2` and
source `pre_rmsnorm`. The coefficient projection receives the raw attention input
divided by `max(||input||_2, 1e-6)` in FP32; Q/K/V retain the RMSNorm path.
Both retain their parent's complete 15-layer width-896 recipe, including RoPE,
native Mosaic, initial parameters, W decay 0.1, no a/b decay, seed 42, optimizer,
data, and 7,570 updates. The [exploration](results/pretraining/parametrizations/activations/coefficient_input_norm/README.md)
owns the parent PPL comparisons and open question. Both completed all 7,570
updates and retained the validation-best checkpoint at 7,500. Raw L2 gives best
PPL 14.1313 and 14.0967, versus 14.0953 and 14.0934 in the original-input parents;
the intervention does not improve these single-seed comparisons.

The two independent one-B200 jobs were submitted from the isolated worktree
after committing its frozen execution inputs. Each allocation passed
`coefficient_l2_acceptance` before production, including the composed raw-input
L2/softplus/SoS forward and gradient checks, its 20-update full-shape pilot, and
fresh-process optimizer/data resume. Fresh submissions must satisfy
[cluster policy](../../CLUSTERS.md).

```bash
for run in r35805940a380 r5198d688e9d4; do
  sbatch --parsable --partition=standard --gres=gpu:1 \
    --exclude=akita,collie,dogo,doodle,mastiff,samoyed,terrier \
    --cpus-per-task=16 --mem=128G --time=24:00:00 --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.coefficient_l2_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200
done
```

### Raw-input L2 for e^s h_t(z)

Three runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-26 on Kennel: `e^s h_t(z)`,
`z = softplus(s)`, with the degree-eight affine tanh SoS core at `d_K` 64, the best RoPE polynomial at this shape
(`raeaa47865867`, 14.067; 14.001 at twice the rate), with its coefficient generator reading the raw attention input
at unit L2 norm, at one, two and four times the schedule's learning rate. With the factor `z` raw-input L2 did not
help at the recipe's rate (above). Does it help `e^s h_t(z)`, at the recipe's rate or a larger one?
[Results](results/pretraining/parametrizations/activations/exp_prefactor_raw_l2/README.md).

| Run | Label | Peak, floor rate | Plain-input run |
| --- | --- | --- | --- |
| `rd5daec72b8e7` | `query-sos-m8-exp-prefactor-softplus-input-raw-l2-w-decay` | 1e-3, 1e-4 | `raeaa47865867` (14.067) |
| `r2c608f03d08c` | `query-sos-m8-exp-prefactor-softplus-input-raw-l2-w-decay-lr-double` | 2e-3, 2e-4 | `r39d0469cc122` (14.001, ORCD) |
| `rdd827b2c2b7d` | `query-sos-m8-exp-prefactor-softplus-input-raw-l2-w-decay-lr-quadruple` | 4e-3, 4e-4 | `r365f0c30f632` (14.179, ORCD) |

- **Recipe.** `raeaa47865867` with `attention_coefficient_input_source: pre_rmsnorm` and
  `attention_coefficient_input_normalization: l2` (the projection receives the raw attention input divided by
  `max(||input||_2, 1e-6)` in FP32; Q/K/V keep the RMSNorm path), head RMSNorm's max-abs prescale, and its peak and
  floor rates multiplied by 1, 2 or 4. Each run differs from its plain-input run in the coefficient input alone and
  starts from the partner's parameters.
- **Kernels.** The Mosaic `query_softplus_times_exp` kernels on a B200 or H100. Raw-input L2 under a score prefactor
  is admitted here (`configs/base.py`, `attention/multihead.py`): the generator normalizes its input before
  projection, for any score function. `test_softplus_sos_raw_input.py` gains its CPU case and the Mosaic
  `e^s h_t(z)` case of the composed forward and gradient check against FP64, which passed on a B200 before the
  three runs started (job 15649) and in each run's acceptance on its GPU.
- **Acceptance.** The [adapter](wide_exp_prefactor_sos_l2_acceptance.py) pins the partner, admits the three rates
  alone, checks every initial array against the partner's and adds the L2 feature tests to both stages.
- **Time limit.** The partner trained in 6.3 h on a B200; 12 hours leave acceptance's two-hour reserve.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`; dogo stays excluded while no placeholder holds its faulty H100,
and while nodes' driver libraries mismatch their kernel module the jobs carry the
[library-path override](../../CLUSTERS.md):

```sh
for run in rd5daec72b8e7 r2c608f03d08c rdd827b2c2b7d; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=standard,long --time=12:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G --nice=10 \
    --exclude=dogo,mastiff,collie,samoyed,doodle,terrier,akita --job-name="$run" --output="$d/training.log" \
    --error="$d/training.log" scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.wide_exp_prefactor_sos_l2_acceptance "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,H100
done
```

## Softplus and sum-of-squares composition

The two runs opened on 2026-11-13 test query-conditioned degree-eight sum-of-squares
cores with softplus inputs, on the 15-layer width-896 Transformer++ recipe with
RoPE and coefficient-projection W decay. Their home cluster is Kennel. The
[softplus_sos results](results/pretraining/parametrizations/prefactors/softplus_sos/README.md) own the explicit
controls, findings, limitations, and open question.

Write `z = softplus(Q_t K_i^T / sqrt(d_K))`. Both cores use generated factors
`F_j(x_t) = f_j (1 + b_j + a_j tanh(W_j^T x_t)) / 2`, with fixed Taylor square
factors `f`. Split their nine factors into `A_0..A_4` and `B_0..B_3`, giving
`h_t(z) = (sum_j A_j z^j)^2 + (sum_j B_j z^j)^2`.

| Run | Weight | `attention_degree` | `attention_coefficient_input_power` |
| --- | --- | ---: | ---: |
| `r41a4c74c5f58` | h_t(z) | 8 | 0 |
| `r841f35a24241` | z h_t(z) | 9 | 1 |

`attention_degree` always records the total expanded degree. Both retain a
SoS core of degree eight and the same 200,150,806 parameters. Both start from
`reeefbcc19abf`'s exact initial arrays (`b=1`, `a=0`, random W), so h starts as
T_8. The prefactor prepends a structural zero to the expanded coefficient vector;
it adds no parameter and makes the negative-score tail vanish. The first run
retains a learnable baseline. Coefficient W decays at 0.1; a and b do not.

The new runs preserve the control's model, data stream, seed 42, global batch
256, microbatch 16, 7,570 updates, LR schedule, canonical QK setup, and per-head
output RMSNorm. Gradient-event capture is enabled under the standard policy.
Expanded coefficients and all-update gradient-window statistics remain in run
measurements. The softplus transform is evaluated inside Mosaic's causal tiles;
production does not use the blocked JAX backend. FP32 expansion can still incur
cancellation, so algebraic nonnegativity is not a floating-point guarantee.

The [acceptance adapter](softplus_sos_acceptance.py) pins the SoS control recipe,
checks exact initial parameter fingerprints and counts, and requires CPU tests,
GPU forward/backward reference checks, the full-shape pilot, and fresh-process
resume. Hardware admission is H100 or B200. The transformed Mosaic and SoS kernel
qualification passed all 102 cases on B200
([validation record](../../scaffolds/transformer/validation/README.md#softplus--query-sos-on-mosaic-b200-kernels-2026-11-13));
B300 remains unqualified for the transformed kernels. Qualification, from this worktree:

```bash
mkdir -p scaffolds/transformer/validation/logs
sbatch --output=scaffolds/transformer/validation/logs/softplus-sos-%j.log \
  scaffolds/transformer/validation/qualify_softplus_sos.sbatch "$(git rev-parse HEAD)"
```

After qualification, independently submit each run on an available qualified GPU,
using the live standard/long limits from `CLUSTERS.md`. On B200 use:

```bash
run=r41a4c74c5f58  # separately repeat for r841f35a24241
sbatch --partition=standard --nodelist=shiba --exclude=collie,samoyed,doodle,terrier,akita,mastiff,dogo \
  --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=24:00:00 \
  --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.softplus_sos_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200
```

Each job qualifies its own allocation before training. Its source, environment,
configs and study membership remain frozen while it can run or requeue.


### Degree-twelve softplus–SoS pair

Added 2026-11-15 on Kennel at the user's request. These are fresh training runs
at the same 15-layer width-896 shape, seed 42, 2,048-token context and 7,570-update
budget as the degree-eight pair. Only the core degree changes. RoPE, canonical
QK RMSNorm/head scales, attention-output head RMSNorm, the data stream, global
batch 256, microbatch 16, and AdamW schedule remain matched. The coefficient
projection W decays at 0.1; a and b remain exempt. No forget or distance gate is added.

| Run | Weight, z = softplus(s) | SoS core degree | Total degree |
| --- | --- | ---: | ---: |
| `rc5aac8f37a2e` | h_t(z) | 12 | 12 |
| `rf637de9b65b1` | z h_t(z) | 12 | 13 |

Both use thirteen generated square-factor coefficients: A has degree six and B
has degree five, with h = A^2 + B^2. Both start at the degree-twelve SoS control
`r3d52b7ab43d1`'s exact initial arrays (200,905,126 parameters), giving h = T_12.
The prefactor adds no learned parameters. Initial factors keep the existing
Taylor scaling; there is no coefficient-input normalization or LR multiplier.

The shared Mosaic arithmetic is reused. Degree thirteen is admitted only for
softplus at d_K=d_V=64 and the tested 512/2,048-token lengths. Other transforms
retain their previous degree limit. The acceptance adapter checks both complete
recipes and initial parameter hashes, CPU expansion/decay masks, independent
FP64 direct-factor forward and gradient references, full-shape throughput,
training and fresh-process checkpoint resume before production. GPU eligibility
is H100/B200; each granted device must pass its allocation's acceptance.

Submit independently from the isolated worktree, after checking the live
standard/long allowances. The first submission uses the remaining standard
slot; the second uses long, with no scheduling dependency:

```bash
run=rc5aac8f37a2e; partition=standard
# Separately: run=rf637de9b65b1; partition=long
sbatch --partition="$partition" --exclude=akita,mastiff,collie,samoyed,doodle,terrier \
  --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=24:00:00 \
  --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.softplus_sos_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H100,B200
```

The existing [softplus–SoS topic](results/pretraining/parametrizations/prefactors/softplus_sos/README.md)
contains the explicit degree-matched controls and the open comparison.

### The 12-layer width-640 shape at 1x, 2x and 4x

Added 2026-11-16 at the user's request. Six runs train the two degree-twelve compositions at the 12-layer
width-640 shape with 1, 2 and 4 times its 1x budget: `rf637de9b65b1`'s `z h_t(z)` with `z = softplus(s)` and a
query-conditioned SoS core of degree twelve (`attention_degree: 13`, `attention_coefficient_input_power: 1`), and
`rc5aac8f37a2e`'s `h_t(z)` without the prefactor (`attention_degree: 12`, `attention_coefficient_input_power: 0`).
Home cluster: **Kennel**. All six are complete: `z h_t(z)` reaches validation-best 17.397, 15.671 and 14.551 at
1x, 2x and 4x, 0.88%, 0.63% and 0.37% below exp, and `h_t(z)` 17.524, 15.726 and 14.594, 0.15%, 0.29% and 0.08%
below it; at 4x `z h_t(z)` is 0.15% below raw-score SoS (14.573). Results, comparisons, findings and limits: the
[results](results/pretraining/scalings/l12_d640/softplus_sos/README.md). The 4x `z h_t(z)` run, `r3474c2559dd7`,
takes head RMSNorm's max-abs prescale and is launched with the [max-abs runs](#max-abs-alibi-exp-and-12-layer-width-640-4x-runs).

| Run | Label | Updates | Warmup | Validation |
| --- | --- | ---: | ---: | --- |
| `r3b9c8cc6fab8` | `query-m12-sos-softplus-prefactor-w-decay-l12-d640-1x` | 7,551 | 454 | every 100 through 1,500, then every 500 |
| `re7593f1d0a4c` | `query-m12-sos-softplus-prefactor-w-decay-l12-d640-2x` | 15,103 | 908 | every 200 through 3,000, then every 1,000 |
| `r3474c2559dd7` | `query-m12-sos-softplus-prefactor-w-decay-l12-d640-4x-max-abs-head-rms` | 30,205 | 1,815 | every 400 through 6,000, then every 2,000 |
| `r5a18841b21b5` | `query-m12-sos-softplus-w-decay-l12-d640-1x` | 7,551 | 454 | every 100 through 1,500, then every 500 |
| `r83fa09df3931` | `query-m12-sos-softplus-w-decay-l12-d640-2x` | 15,103 | 908 | every 200 through 3,000, then every 1,000 |
| `r0623d3020268` | `query-m12-sos-softplus-w-decay-l12-d640-4x` | 30,205 | 1,815 | every 400 through 6,000, then every 2,000 |

- Recipes: `rf637de9b65b1` and `rc5aac8f37a2e` derived with `derive_recipe.py --partner <run> --layers 12
  --width 640 --budget 1` (`2`, `4`) and allocated with `scaffolds.records create`; at each budget the two
  recipes differ only in `attention_degree` and `attention_coefficient_input_power`: 10 heads, SwiGLU width 1,664, batch
  128 × 2,048 tokens, 38 validation batches, coefficient-projection std 1/sqrt(640), 99,986,216 parameters; the
  exp runs' schedules at this shape. Seed, data order, learning-rate schedule, W decay (a and b exempt), RoPE, QK
  setup, output head RMSNorm and gradient-event capture are the partner's. Beyond these, execution paths and
  labels, each recipe writes `attention_coefficient_input_source: post_rmsnorm`, the scaffold default the partner
  loads with.
- Acceptance: [`softplus_sos_acceptance`](softplus_sos_acceptance.py) selects the raw-score SoS control by SoS
  core degree, depth, width and update count, and requires the recipe to be the control's but for the score
  transform, degree, input power and gradient-event capture. The 2x runs' control is the 2x raw-score SoS run
  `r08be7093202a` (recipe SHA256 `4683fd9d`) and the 4x runs' `r775f6499974f` (`a5576599`), compared without
  its max-abs prescale. No raw-score SoS
  run of core degree twelve exists at 1x here, so the 1x runs' control is `r08be7093202a` with derive_recipe's
  1x schedule in place of its own. The adapter pins each control's seed-42 parameter fingerprint and count,
  computed on CPU: `c8a7ed88` and 99,986,216 for both controls, the values computed for each of the six runs
  (initialization does not depend on the budget, and the prefactor adds no parameter).
- Kernels and GPUs: the Mosaic transformed SoS kernels at total degree thirteen (twelve without the prefactor), on one H100 or B200; the
  adapter refuses other GPU types, and B300 remains unqualified for these kernels. Their composed GPU suite
  passed in the acceptance of `rc5aac8f37a2e` on `dogo`'s H100 SXM (job 2981) and of `rf637de9b65b1` on
  `shiba`'s B200 (job 2982), and again on `dogo`'s H100 SXM in job 4513, an acceptance of the 4x `z h_t(z)`
  recipe; the five runs launched here reused that pass by matching test identity (each record's
  `acceptance.summary.reused_tests`, which also lists reused CPU test stages), and each run's acceptance ran its
  own initialization, pilot and resume checks.
  `mastiff` (H100 PCIe) is excluded: Slurm grants its failing H100 to one-GPU jobs first (CLUSTERS.md). B200
  jobs run in the worktree's `.venv-cuda13`. Every update of the five runs launched here trained on `dogo`'s H100
  SXM, in the CUDA 12 environment; their attempts granted `shiba`'s B200 were preempted during acceptance, before
  any update. The 4x `z h_t(z)` run trained on `shiba`'s B200.
- Time limits: 1.4 times the upper H100 SXM projection, for the estimate's uncertainty and `dogo`'s variation
  between attempts, plus acceptance's two-hour reserve, rounded up to whole hours. A projection is the run's
  training time plus its 28 validations at 25–40 s each, checkpoints included (their time on `dogo` at this
  shape). Training time per update:
  - H100 SXM, 0.97–1.06 s: `rc5aac8f37a2e`'s 3.34 s on `dogo` (core degree twelve without the prefactor,
    reference shape) times the prefactor's 1.04–1.06 at core degree eight (`r841f35a24241` over `r41a4c74c5f58`,
    B200) times this shape's 0.28–0.30 of the reference's time on H100s (raw-score SoS and softplus input at
    degree twelve on `mastiff`; fixed coefficients at degree eight on `dogo`, `rd77db79142e6` over
    `ra040de24096c`).
  - B200, 0.88–0.91 s: `rf637de9b65b1`'s 2.85 s times 0.31–0.32, the ratio on Blackwell (direct query at degrees
    eight and twelve and fixed Taylor at degree twelve on `akita`'s B300). No run at this shape has trained on a
    B200.
  - Without the prefactor, 0.94–1.00 s on the H100 SXM (`rc5aac8f37a2e`'s 3.34 s times 0.28–0.30) and, by the
    prefactor's 1.04–1.06, less than the prefactor runs on the B200: the table's projections bound these runs
    too, and their limits are the same.

  Validations add 9–17 % to the 1x run's training time, 4–8 % at 2x and 2–4 % at 4x, against 5 % at the
  reference shape: a validation covers the same tokens at both shapes, an update half as many here. The
  softplus-input degree-twelve runs at this shape took 1.00–1.03 s per update on `dogo`, validations included.

  | Run | H100 SXM projection, hours | B200 projection, hours | Limit, hours |
  | --- | ---: | ---: | ---: |
  | 1x | 2.2–2.5 | 2.1–2.2 | 6 |
  | 2x | 4.3–4.8 | 3.9–4.1 | 9 |
  | 4x | 8.4–9.2 | 7.6–8.0 | 15 |

  Acceptance projects again from its pilot on the granted GPU and refuses an allocation whose projection
  exceeds the limit less two hours: 4, 7 and 13 hours, about 1.91, 1.67 and 1.55 s per update.

  On `dogo` the trainer ran 2.45 and 4.68 hours at 1x and 2x with the prefactor and 2.34, 4.39 and 8.53 at 1x, 2x
  and 4x without it (`completion.json`), within the H100 SXM projections.

Branch `claude/l12-d640-softplus-sos`. Five runs were submitted on 2026-11-17 from the worktree root at launch
commit `9251ea11`, after the frozen execution set was committed, each as one job with no dependency on `long`
(jobs 4514–4518), all excluding `akita`,
`mastiff`, `collie`, `samoyed`, `doodle` and `terrier`. `dogo` stayed eligible: the placeholder holding its
failing H100 (job 4436, CLUSTERS.md) outlasted every start and requeue. Attempts granted `shiba`'s B200 (1x
`z h_t(z)`, 2x and 4x `h_t(z)`) or, once, `dogo` (2x `z h_t(z)`) were preempted during acceptance, before any
update, and requeued in the same job; the 4x `h_t(z)` run was preempted again at update 215, before its first
checkpoint, and restarted from update 0. Each record lists its job and attempts and the artifact-root locations
of its validation-best checkpoint, kept gradient-event states and log. The jobs as submitted:

```bash
submit() {  # partition, time, adapter, GPU types, excluded nodes, run
  sbatch --parsable --partition="${1:?standard or long}" --time="$2" --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude="$5" --job-name="$6" --output="experiments/transformer_pp/runs/$6/training.log" \
    --error="experiments/transformer_pp/runs/$6/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$3" \
    "experiments/transformer_pp/runs/$6/config.yaml" "$(git rev-parse HEAD)" 1 "$4"
}
EXCL=akita,mastiff,collie,samoyed,doodle,terrier
submit long 15:00:00 softplus_sos_acceptance H100,B200 $EXCL r0623d3020268      # 4x, no prefactor, job 4514
submit long 9:00:00 softplus_sos_acceptance H100,B200 $EXCL re7593f1d0a4c       # 2x, job 4515
submit long 9:00:00 softplus_sos_acceptance H100,B200 $EXCL r83fa09df3931       # 2x, no prefactor, job 4516
submit long 6:00:00 softplus_sos_acceptance H100,B200 $EXCL r3b9c8cc6fab8       # 1x, job 4517
submit long 6:00:00 softplus_sos_acceptance H100,B200 $EXCL r5a18841b21b5       # 1x, no prefactor, job 4518
```

## Score MLP

Can a learned MLP of the score and the query token replace exp? The conventional score MLP
replaces the kernel of unnormalized attention with

$$f(s, x_t) = b_{\mathrm{out}} + \frac{1}{\sqrt{J}}\sum_{j=1}^{J} a_j\,\mathrm{SiLU}\big(w_j s + U_j^\top x_t + b_j\big),$$

where $s$ is the query–key score and $x_t$ the query token's pre-attention RMSNorm activation;
head output RMSNorm follows. The slopes $w_j$, input weights $U_j$, readout weights $a_j$ and
both biases are learned per layer and head and do not depend on the token. The slopes and
readout weights start from $\mathcal{N}(0, 1)$, the input weights from $\mathcal{N}(0, 1/896)$,
and the biases at zero, drawn from a separate stream so that the backbone keeps its reference
initialization. Ordinary weight decay applies to the weights, not the biases. `rea8b942672f4`
(`J = 4`) and `rfc68c6d26f40` (`J = 8`) copy `query-m4-head-scale` (`r2b22f2ff6461`) except
for this kernel, on the fused score-MLP kernel (`attention_backend: fused`). The
[scaffold API](../../scaffolds/transformer/README.md#score-mlp-attention) specifies every
score-MLP form, and the [score MLP collection](results/pretraining/alternative_attention/mlp/score_mlp/README.md) compares the two
runs with exp and the degree-four controls.

Home cluster: Kennel. Worktree `worktrees/plain-score-mlp`, branch `codex/plain-score-mlp`,
one B300 each. With both worktree environments synced and the inputs committed:

```bash
for run in rea8b942672f4 rfc68c6d26f40; do
  sbatch --parsable --partition=standard --gres=gpu:b300:1 --cpus-per-task=16 --mem=128G \
    --time=24:00:00 --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B300
done
```

The launcher qualifies the conventional outputs and gradients, a full-model pilot, and a
fresh-process checkpoint resume in each allocation before production.

## Static sum-of-squares comparison

Six runs opened on 2026-11-17 compare static SoS with the corresponding query SoS
models on Kennel. The [static_sos results](results/pretraining/parametrizations/prefactors/static_sos/README.md)
record the question, all run/control IDs, parameterization and open question.
Each recipe preserves its query partner's model, data, seed and 7,570-update budget.
Only the coefficient generator is replaced by per-layer/head static factors:
`attention_static_sos_parameterization: relative_taylor` learns b=1 with
F_j=f_j(1+b_j)/2. W and a are absent, factors receive no weight decay, and their
initial effective values reproduce the same Taylor core. Core degrees 8/12 use
9/13 factor coordinates; the softplus prefactor changes total degree to 9/13.
Gradient-event capture is enabled for all six runs.

The [acceptance adapter](static_sos_acceptance.py) pins the six query recipes,
checks actual initialized backbone arrays, factor values and optimizer decay
masks, and runs independent FP64 direct-square forward/gradient references,
a full-shape pilot and fresh-process resume. Production reuses Mosaic kernels;
GPU admission is H100 or B200. Each run uses one GPU with independent scheduling.

From the isolated worktree, sync both locked environments as documented in
[CLUSTERS.md](../../CLUSTERS.md), inspect live standard/long allocations, then:

```bash
launch_commit=$(git rev-parse HEAD)
for run in r0e32dd2bd3f7 rdc8b04b223af r54f771e54722 r1b9e2e69f7f0 ra3bffee9a528 r28a991faed4f; do
  sbatch --partition=standard,long --exclude=akita,mastiff,collie,samoyed,doodle,terrier \
    --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=24:00:00 \
    --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.static_sos_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$launch_commit" 1 H100,B200
done
```

Keep the execution source, lock, recipes and study membership frozen while any
job can run or requeue. Records contain the granted partition, GPU and job ID.

The same comparison includes two core-degree-four static runs:
`r6d4217061453` uses SoS on softplus scores, and `r91e0c1bb8458` adds the
softplus prefactor. Their recipes differ from the corresponding static core-eight
runs only in degree and run identity. They use five relative-Taylor factors per
layer/head, initialized to T4(z), with total degrees four/five respectively.
The adapter derives a degree-four initialization reference from the pinned
degree-eight query recipe; this does not imply an existing degree-four query run.

These two execute from the separate `static-sos-m4` worktree. After syncing its
own locked CUDA 12/13 environments and checking the live allowances, submit only
these IDs from that worktree:

```bash
launch_commit=$(git rev-parse HEAD)
for run in r6d4217061453 r91e0c1bb8458; do
  sbatch --partition=standard,long --exclude=akita,mastiff,collie,samoyed,doodle,terrier \
    --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=24:00:00 \
    --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.static_sos_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$launch_commit" 1 H100,B200
done
```
### Static SoS under exp of the raw score

Four runs, requested 2026-12-01 on Kennel. The static SoS above stops at the softplus prefactor (best `z h(z)` with a
degree-twelve core, 14.121, 0.95% below exp's 14.257), and the best kernel at this width since, `e^s h_t(z)` with
query coefficients (degree-eight core 14.067, and 14.001 at double the rate on ORCD), has no static counterpart. Each
run is a query `e^s h_t(z)` recipe, the degree-eight core `raeaa47865867` or the degree-twelve core `r99fe75016666`,
with the static relative-Taylor factors in place of the query generator (the six settings between `ra3bffee9a528` and
`r841f35a24241`) and head RMSNorm's max-abs prescale, at the recipe's rate and double: `e^s h(z)`, one learned sum of
squares per head for every query.

| Run | Label | Core degree | Peak, floor rate | Query partner |
| --- | --- | ---: | --- | --- |
| `ra27313ba785a` | `static-sos-m8-exp-prefactor-softplus-input` | 8 | 1e-3, 1e-4 | `raeaa47865867` |
| `r5373bdd75d07` | `static-sos-m8-exp-prefactor-softplus-input-lr-double` | 8 | 2e-3, 2e-4 | `raeaa47865867` |
| `r7d2dd27b3efb` | `static-sos-m12-exp-prefactor-softplus-input` | 12 | 1e-3, 1e-4 | `r99fe75016666` |
| `r78b0c2ad4a69` | `static-sos-m12-exp-prefactor-softplus-input-lr-double` | 12 | 2e-3, 2e-4 | `r99fe75016666` |

- **Kernel.** Static SoS reaches the query-polynomial kernels as every query's equal coefficients; under exp of the
  raw score it takes the Mosaic kernel its query partners train on, on an H100 or B200. The static-SoS rules admit exp
  of the raw score as their only prefactor, without an input power, and the static-SoS tests gain its forward and
  gradients against FP64, its model against the query model at the Taylor start, and its Mosaic cases.
- **Initialization.** Every array but the coefficient generator's is the partner's, bit for bit; the static factors
  start at the Taylor factorization, where the query generator's amplitude is zero, so every run starts as its
  partner's function.
- **Acceptance.** The [adapter](static_exp_prefactor_sos_acceptance.py) pins both partners, admits each core at each
  rate alone and checks the initial arrays. The partners trained at 2.9 s per update on an H100 (degree eight) and
  3.5 s on a B200 (degree twelve), so 12 hours leave acceptance's reserve.
- [Results](results/pretraining/parametrizations/prefactors/static_exp_prefactor_sos/README.md).

Submit from the study's worktree after committing the frozen execution set and checking the live allowances,
`squeue -u lucastor` and node `AllocTRES`, without a [driver-library override](../../CLUSTERS.md):

```sh
for run in ra27313ba785a r5373bdd75d07 r7d2dd27b3efb r78b0c2ad4a69; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=standard,long --time=12:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=akita,dogo,mastiff,collie,samoyed,doodle,terrier --nice=10 --job-name="$run" \
    --output="$d/training.log" --error="$d/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.static_exp_prefactor_sos_acceptance \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,H100
done
```

## Softplus polynomials with structural zero constants

Opened 2026-11-18 on Kennel. Three fresh Transformer++ runs test a vanishing
negative-score tail without an input prefactor, at total degree eight. They use
an isolated worktree and branch, `codex/softplus-zero-constant`. The existing
[zero_constant results](results/pretraining/other/zero_constant/README.md)
own the explicit controls, comparison limits, and open question.

| Variant | Run | Structural restriction | Recipe parent |
| --- | --- | --- | --- |
| Query | `rb5b604ae829a` | c0=0; learn r1..r8 | `ra3b54e2489f8` |
| Static | `rc28ef4dbe26d` | c0=0; learn r1..r8 | `r9c69dd7cfc8d` |
| Query SoS | `r7d5baf55104e` | U0=V0=0; learn U1..U4,V1..V3 | `r41a4c74c5f58` |

All use `z=softplus(s)`, RoPE, the 15-layer width-896 shape, canonical QK RMSNorm
and per-head score scales, per-head output RMSNorm, the original coefficient
inputs after RMSNorm without L2 normalization, seed 42, batch 256, microbatch
16, and 7,570 updates. The LR schedule, validation data, and reporting cadence
match the parents. WD is 0.1 on backbone matrices and query/SoS coefficient W;
query amplitudes and biases and static polynomial coefficients retain their
established no-decay policy. All three capture gradient events.

`attention_coefficient_zero_constant: true` removes the coordinates from the
trainable parameter arrays; they cannot become nonzero under AdamW. Query and
Static initialize at `T8(z)-1`. SoS retains the nonconstant coordinates of the
parent Taylor factorization and fixes both factor constants to zero, giving
`(U_T8(z)-U_T8(0))² + (V_T8(z)-V_T8(0))²` initially. This is a degree-eight
polynomial with expanded c0=c1=0, not `T8(z)-1` and not `z*h(z)`. Its weight
vanishes at least quadratically in z. The surviving random W columns are exact
slices of the parent's draws. No checkpoint is used to initialize these runs.

The [acceptance adapter](softplus_zero_constant_acceptance.py) pins each parent
recipe, verifies surviving initial parameters and backbone identity, and requires
CPU algebra/update/diagnostic tests, GPU outputs and all operand gradients
against an independent reference, the full-shape 20-update pilot, and fresh-process
resume. Production uses native Mosaic transformed-polynomial kernels; static
coefficients broadcast over queries with summed gradients. H100 and B200 are
admitted; these submissions request B200 on Kennel. The blocked implementation
is used only for references and evaluation diagnostics.

Submit all three independently from their worktree after committing the frozen
execution set and checking live standard/long allowances:

```bash
submit_zero_constant() {  # partition, run
  local partition="$1" run="$2"
  sbatch --partition="$partition" --nodelist=shiba \
    --exclude=akita,collie,dogo,doodle,mastiff,samoyed,terrier \
    --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=24:00:00 \
    --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.softplus_zero_constant_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200
}
submit_zero_constant standard rb5b604ae829a
submit_zero_constant standard rc28ef4dbe26d
submit_zero_constant long r7d5baf55104e
```

Submitted at `8fc456c3`: Query job 6509 and Static job 6510 on standard; SoS job
6511 on long. All three were granted one B200 each on shiba and entered acceptance.
The two standard submissions fill the two remaining slots under the current
four-GPU user allowance; the independent SoS submission uses long.

Every allocation qualifies before production. Check each run's authoritative
`record.json` for its submission, acceptance, and current outcome. Code, lock,
recipes, and study membership remain frozen while any of these jobs can run or requeue.

## Score prefactors, swish and narrow keys

Thirteen runs at the 15-layer width-896 reference shape and 1x budget (7,570 updates), requested 2026-11-20 on
Kennel. Notation: `s` is the
score, `z = softplus(s)`, `h_t` a query-conditioned sum-of-squares polynomial of core degree eight (as in
`r841f35a24241`, `z h_t(z)`: best 14.095), `p` a degree-eight polynomial with direct coefficients and `p_t` its
query-conditioned form. Each recipe is its partner's (`derive_recipe.py --partner`, same shape and budget) with only
the listed settings changed, plus gradient-event capture where the partner lacks it (except A1, which keeps its
pointwise partners' and the pinned exp control's setting, without capture); seed (42), data order, QK
RMSNorm with per-head scale, reference initialization, per-head output RMSNorm, RoPE and the query coefficients' W
decay are the partner's.

| Group | Run | Label | Weight | Partner | Adapter |
| --- | --- | --- | --- | --- | --- |
| A1 | `r8a9fd53dacfd` | `swish-head-rmsnorm-rope` | `swish(s) = s sigmoid(s)` | `r266c5dd1f935` | pointwise |
| B2 | `r8d6683db38a8` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk8` | `z h_t(z)`, `d_K` 8 | `r841f35a24241` | key width |
| B3 | `r79abb4d7292c` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk16` | `z h_t(z)`, `d_K` 16 | `r841f35a24241` | key width |
| C1 | `r2026eaa99f9a` | `static-m8-softplus-input` | `p(z)`, static | `r9c69dd7cfc8d` | direct softplus |
| C2 | `rd00848e00f1d` | `static-m8-softplus-input-times-input` | `z p(z)`, static | `r9c69dd7cfc8d` | direct softplus |
| C3 | `r7f80334aafbd` | `query-m8-dk64-w-decay-softplus-input-times-input` | `z p_t(z)` | `ra3b54e2489f8` | direct softplus |
| D1 | `r41662adb22fa` | `query-sos-m8-softplus-prefactor-raw-input-w-decay` | `softplus(s) h_t(s)` | `reeefbcc19abf` | softplus SoS |
| D2 | `r6525664e6696` | `query-sos-m8-exp-prefactor-raw-input-w-decay` | `exp(s) h_t(s)` | `reeefbcc19abf` | softplus SoS |
| D3 | `raeaa47865867` | `query-sos-m8-exp-prefactor-softplus-input-w-decay` | `exp(s) h_t(z)` | `reeefbcc19abf` | softplus SoS |
| D4 | `r8f56a5b7e525` | `query-sos-m8-sigmoid-prefactor-raw-input-w-decay` | `sigmoid(s) h_t(s)` | `reeefbcc19abf` | softplus SoS |
| D5 | `r5d578a29f080` | `query-sos-m8-sigmoid-prefactor-softplus-input-w-decay` | `sigmoid(s) h_t(z)` | `reeefbcc19abf` | softplus SoS |
| D6 | `re6846615ffe2` | `query-sos-m8-swish-prefactor-raw-input-w-decay` | `swish(s) h_t(s)` | `reeefbcc19abf` | softplus SoS |
| D7 | `r50c893fe159c` | `query-sos-m8-swish-prefactor-softplus-input-w-decay` | `swish(s) h_t(z)` | `reeefbcc19abf` | softplus SoS |

- **A, fixed kernel.** `swish(s) = s sigmoid(s)` after the new swish transform on the fixed degree-one coefficients
  `[0, 1]`, as the sigmoid (`r88d8654a8a1d`, 16.135) and softplus (`r266c5dd1f935`, 15.744) baselines; its weights
  are signed (minimum -0.2785). Initialization and decay mask are the exp control `r6a76e7fbde45`'s (198,453,586
  parameters). Results: [swish](results/pretraining/alternative_attention/fixed_kernels/swish/README.md).
- **B, key width.** `qk_head_dim` 8 or 16 (`value_head_dim` stays 64) for `z h_t(z)` (`r841f35a24241`, the
  Mosaic `query_softplus` kernel at degree nine). Narrower keys drop 18-21 M Q/K parameters and run QK RMSNorm over
  8 or 16 channels; every other initial array is the partner's, bit for bit. Results:
  [dk_scaling/narrow_keys](results/pretraining/polynomial/dk_scaling/narrow_keys/README.md), beside the query
  polynomial at `d_K` 8 and 16 (`r16b23893884d`, 16.854; `rd10c2ebe1181`, 15.413).
- **C, direct coefficients of z.** Static `p(z)` keeps a learnable constant (`r9c69dd7cfc8d`'s Taylor start
  `c_r = 1/r!` including `c_0 = 1`, so `p` starts at `T_8(z)`, about `1 + e^s`; a zero-start static control would
  need a new scaffold option); static `z p(z)` and query `z p_t(z)` multiply by the prefactor `f = softplus` on
  `phi = softplus`, the latter from `ra3b54e2489f8`'s exact start `z (T_8(z) - 1)`, about `softplus(s) e^s`.
  Results: [softplus_input_prefactors](results/pretraining/parametrizations/prefactors/softplus_input_prefactors/README.md).
- **D, prefactor times SoS.** `W = f(s) h_t(g(s))` with input power zero, `f` a parameter-free prefactor of the raw
  score and `g` the identity or softplus, from `reeefbcc19abf`'s recipe and exact initial parameters (`h_t(s)`,
  14.196). The control `softplus(s) h_t(softplus(s))` is `r841f35a24241` itself, trained through the input power
  (degree nine with a structural zero); the general prefactor computes the same function in exact arithmetic and
  differs only by FP32 rounding (`tests/test_mosaic_score_prefactor.py` compares the two kernels). Results:
  [sos_score_prefactors](results/pretraining/parametrizations/prefactors/sos_score_prefactors/README.md), beside softplus(s) exp(s)
  (`rbd24b948a240`, 14.132) and sigmoid(s) exp(s) (`rd7c9f610e9dc`, 14.186).

Home cluster: Kennel; every record states it.

- **Kernels and GPUs.** The polynomials run on the Mosaic transformed query-polynomial kernels
  ([scaffold](../../scaffolds/transformer/README.md#score-prefactors-on-polynomials)): `query_swish` (A1),
  `query_softplus` at degree nine (B2, B3) and with static coefficients broadcast over queries (C1),
  `query_softplus_times_softplus` (C2, C3), `query_times_<f>` (D1, D2, D4, D6) and `query_softplus_times_<f>` (D3,
  D5, D7). They are admitted on H100 and B200 (B300 is not qualified for them); B200 jobs use the worktree's
  `.venv-cuda13`. Qualification: the [validation record](../../scaffolds/transformer/validation/README.md#score-prefactors-swish-and-qk-width-4-on-mosaic-2026-11-20).
- **Acceptance.** The adapters ([pointwise](pointwise_attention_acceptance.py), [softplus SoS](softplus_sos_acceptance.py),
  [key width](key_width_acceptance.py), [direct softplus](softplus_direct_acceptance.py)) pin each partner's recipe
  and initial parameters (count and SHA256; for narrow keys also every unchanged array) and select the kernels' CPU
  and GPU suites; every allocation also runs the full-recipe pilot, whose projection must fit the allocation less
  two hours, and a fresh-process resume. Each of the 13 recipes passes its adapter's recipe and full-shape
  initialization checks on CPU.
- **Numerics.** At its initial `h_t = T_8`, the exp prefactor's weight (`e^s h_t(s)`, D2; `e^s h_t(z)`, D3) passes
  the FP32 maximum at `s = 65.7`, which makes its row NaN: a numerical failure, not a fallback. From about `s = 28`
  (a weight of 1.8e19) a head output's FP32 mean square overflows; the per-head output RMSNorm then divides that row
  by its largest magnitude first, the same function by RMSNorm's scale invariance, instead of silently zeroing the
  head and its gradient ([scaffold](../../scaffolds/transformer/README.md#unnormalized-output-scaling)). Recorded
  diagnostic score maxima of the related runs are 22-32 (exp 23.4, the D partner 24.2, the control 32.2). Margins
  near 0.5-1% are within the single seed's noise.
- **Time limits.** 1.4 times the upper projection on the slowest GPU type the submission lists (H100 SXM), plus
  acceptance's two-hour reserve, rounded up to whole hours, as for the 12-layer width-640 runs above. A projection
  is the wall clock of 7,570 updates and their 28 validations (`metrics.jsonl` timestamps) of the nearest measured
  run on B200, times 1.25 on `dogo`'s H100 SXM (softplus SoS at degree twelve: `rc5aac8f37a2e`,
  7.39 h on `dogo`; `rf637de9b65b1`, 6.32 h on `shiba` with one more order) and 1.8 more on `mastiff`'s H100 PCIe
  (one run's attempts on both: `rccd2cb5e8bab` 1.80, `r08be7093202a` 1.77, `r53d5bbcac16f` 1.44).

  | Runs | Basis, hours on B200 | B200, h | H100 SXM, h | H100 PCIe, h | Limit, h |
  | --- | --- | ---: | ---: | ---: | ---: |
  | A1 | sigmoid `r88d8654a8a1d` 3.75; softplus `r266c5dd1f935` 3.20-3.79 | 3.8 | 4.8 | 8.6 | 9 |
  | B2, B3 | `r841f35a24241` 5.25-5.58; narrower keys are not slower | 5.6 | 7.0 | 12.6 | 12 |
  | C1 | `rc28ef4dbe26d` 4.89, the same kernel with `c_0 = 0` | 4.9 | 6.1 | 11.0 | 11 |
  | C2 | C1 with the prefactor's +7% (`r841f35a24241` over `r41a4c74c5f58`) | 5.3 | 6.6 | 11.9 | 12 |
  | C3 | `rb5b604ae829a` 5.18 (`c_0 = 0`), +7% | 5.6 | 7.0 | 12.6 | 12 |
  | D1-D7 | `r841f35a24241` 5.25-5.58, the same tile work with `f = z`, +7% | 6.0 | 7.5 | 13.5 | 13 |

  `mastiff` is excluded: its projections are about twice B200's, and CLUSTERS.md excludes it for one-GPU jobs until
  its failing H100 is reset. Admitting it would take limits from its column by the same rule (15-21 h). `dogo` is
  excluded as well while no placeholder of ours holds its failing H100 (below), so the runs take `shiba`'s B200s;
  the H100 SXM limits still hold if `dogo` is readmitted.

Submit from the worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES` (never preempt lucastor). The four-GPU standard lane takes
A1, B2 and B3, the rest go to long:

```bash
submit() {  # partition, time limit, adapter, GPU types, excluded nodes, run
  sbatch --parsable --partition="${1:?standard or long}" --time="$2" --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude="$5" --job-name="$6" --output="experiments/transformer_pp/runs/$6/training.log" \
    --error="experiments/transformer_pp/runs/$6/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$3" \
    "experiments/transformer_pp/runs/$6/config.yaml" "$(git rev-parse HEAD)" 1 "$4"
}
# dogo's H100 at Slurm index 4 fails CUDA initialization (CLUSTERS.md) and would be the first GPU a pending job gets
# there. Drop dogo from the list only while a placeholder job of ours holds that GPU.
mosaic=akita,dogo,mastiff,collie,samoyed,doodle,terrier  # B200 (shiba)
submit standard 9:00:00 pointwise_attention_acceptance B200,H100 "$mosaic" r8a9fd53dacfd       # A1
for run in r8d6683db38a8 r79abb4d7292c; do                                                        # B2, B3
  submit standard 12:00:00 key_width_acceptance B200,H100 "$mosaic" "$run"
done
submit long 11:00:00 softplus_direct_acceptance B200,H100 "$mosaic" r2026eaa99f9a               # C1
submit long 12:00:00 softplus_direct_acceptance B200,H100 "$mosaic" rd00848e00f1d               # C2
submit long 12:00:00 softplus_direct_acceptance B200,H100 "$mosaic" r7f80334aafbd               # C3
for run in r41662adb22fa r6525664e6696 raeaa47865867 r8f56a5b7e525 r5d578a29f080 re6846615ffe2 \
    r50c893fe159c; do                                                                             # D1-D7
  submit long 13:00:00 softplus_sos_acceptance B200,H100 "$mosaic" "$run"
done
```

### e^s h_t(z) with a degree-four core

`r3729a38fe9bf` (`query-sos-m4-exp-prefactor-softplus-input-w-decay`, requested 2026-12-06) is D3 with a degree-four
SoS core: the raw-score degree-four query SoS run `r016b914d927a` (14.642) with `z = softplus(s)`, the `exp`
prefactor and gradient-event capture, and its exact initial parameters. It completes the
[Learned polynomials](results/diagnostics/learning_dynamics/learned_polynomials/README.md) degree-four row and the
[core-degree results](results/pretraining/parametrizations/prefactors/exp_prefactor_core_degree/README.md).
The softplus-SoS adapter pins `r016b914d927a` as its degree-four control and admits prefactors at the degree-four
and degree-eight controls. Degree four is in the Mosaic prefactor kernels' qualified range (`test_mosaic_score_prefactor.py`
covers degrees 1, 4 and 8). It trains on `shiba`, since `dogo` and `mastiff` refuse `scontrol` inside jobs (CLUSTERS.md):

```bash
sbatch --parsable --partition=long --gres=gpu:b200:1 --cpus-per-task=16 --mem=128G --time=12:00:00 --nice=1000 \
  --exclude=akita,collie,samoyed,doodle,terrier,dogo,mastiff --export=ALL,TRANSFORMER_STALL_MINUTES=60 \
  --job-name=r3729a38fe9bf --output=experiments/transformer_pp/runs/r3729a38fe9bf/training.log \
  --error=experiments/transformer_pp/runs/r3729a38fe9bf/training.log \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.softplus_sos_acceptance \
  experiments/transformer_pp/runs/r3729a38fe9bf/config.yaml "$(git rev-parse HEAD)" 1 B200
```

### Shifted exp and softmax at narrow keys

Four more runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-20 on Kennel. Each recipe is
its partner's (`derive_recipe.py
--partner`, same shape and budget) with only the listed settings changed; `value_head_dim` stays 64 and seed (42),
data order, QK RMSNorm with per-head scale, reference initialization and RoPE are the partner's.

| Group | Run | Label | Weight | Partner | Change | Adapter |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | `r2739c80cc032` | `exp-head-scale-row-max-dk4` | `exp(s)`, `d_K` 4 | `r6a76e7fbde45` | `qk_head_dim: 4`, `attention_exp_shift: row_max` | key width |
| S1 | `reaca8ac9420c` | `softmax-head-scale-dk4` | softmax, `d_K` 4 | `r9040f12f3d80` | `qk_head_dim: 4` | key width |
| S2 | `r6f65dc73550a` | `softmax-head-scale-dk8` | softmax, `d_K` 8 | `r9040f12f3d80` | `qk_head_dim: 8` | key width |
| S3 | `r328466965c2b` | `softmax-head-scale-dk16` | softmax, `d_K` 16 | `r9040f12f3d80` | `qk_head_dim: 16` | key width |

- **E, shifted exp.** Exp's scores at `d_K` 4 reach the FP32 limit of `e^s` (`s = 88.7`): without the shift, this
  recipe overflowed at update 3,954. E1 shifts the exponential by its causal row maximum `m_t`: the fused kernel
  returns `y_t = sum_i e^(s_ti - m_t) v_i` and head RMSNorm divides it by `sqrt(mean(y_t^2) + eps e^(-2 m_t))`, the
  unshifted output in exact arithmetic and finite at any score
  ([scaffold](../../scaffolds/transformer/README.md#unnormalized-output-scaling)). It adds the gradient-event capture
  its October partner predates; the shift adds no parameter (175,872,586).
- **S, softmax.** Normalized softmax (`r9040f12f3d80`, best 14.543) at the narrow widths, with no output scaling,
  like its partner. Narrower keys drop 18.1-22.6 M Q/K parameters (175,859,146, 177,364,546 and 180,375,346 against
  198,440,146); every other initial array is the partner's, bit for bit. Results:
  [dk_scaling/narrow_keys](results/pretraining/polynomial/dk_scaling/narrow_keys/README.md), beside E1, B2 and B3.
- **Kernels and GPUs.** E1 trains on the fused Pallas-Triton kernel's shifted variant, qualified on B300 (job 8461)
  and H100 (job 8464, `dogo`) by the same 80 cases
  ([validation](../../scaffolds/transformer/validation/README.md#row-maximum-shifted-exponential-2026-11-20)).
  S1-S3 train on cuDNN, as their partner: it zero-pads Q and K to the value width 64, so the scores are the narrow
  key's exactly, at width 64's cost. `tests/test_softmax_backends.py`'s cuDNN cases at widths 2-128 pass on B300
  ([job 219252](../../scaffolds/transformer/validation/README.md#b300-cuda-13-environment)), and
  [Attention Scaling](../attention_scaling/README.md) trained it at `d_K` 8-32 on H100 and B300. Both are admitted
  on B300 and H100, not B200.
- **Acceptance.** The [key-width adapter](key_width_acceptance.py) pins `r9040f12f3d80`'s recipe and initial
  parameters at each width beside the other partners', admits `attention_exp_shift: row_max` for the exponential
  alone, and selects the cuDNN GPU cases at widths 4, 8 and 16 for softmax; shared acceptance adds
  `tests/test_exp_row_max_shift.py` to both test stages of E1. Each recipe passes the adapter's recipe and full-shape
  initialization checks on CPU. Every allocation also runs the full-recipe pilot and a fresh-process resume.
- **Time limits.** By the rule above: 1.4 times the upper H100 SXM projection plus two hours, rounded up.

  | Runs | Basis, hours | B300, h | H100 SXM, h | H100 PCIe, h | Limit, h |
  | --- | --- | ---: | ---: | ---: | ---: |
  | E1 | exp without the shift at `d_K` 8 and 16, 3.06-3.09 on B300; the shift costs nothing (fused kernel at `d_K` 4: 3.91 ms per layer, unshifted 3.98); on `dogo`, sigmoid(s) exp(s) `rd7c9f610e9dc` 5.99 | 3.1 | 6.0 | 10.8 | 11 |
  | S1-S3 | `r9040f12f3d80` 2.27 on B300; padding keeps width 64's attention cost; Attention Scaling's cuDNN softmax took 1.88 times as long on `dogo` as on `akita` (`rf7277f076b8f` 2.09, `rbde7fc4c2135` 1.11, four GPUs each) | 2.3 | 4.3 | 7.7 | 9 |

  `mastiff` is excluded: its projections exceed the limits less acceptance's two-hour reserve. `dogo` joins only
  while a placeholder holds its failing H100, as above.

E1 and S1-S3 are launched with the ladder's runs, in the next subsection's order.

### Degree-eight ladder and shifted exp at narrow keys

Six more runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-20 on Kennel. Each recipe is
its partner's (`derive_recipe.py --partner`, same shape and budget) with only `qk_head_dim`
changed; `value_head_dim` stays 64, and seed (42), data order, QK RMSNorm with per-head scale, reference
initialization, RoPE, head RMSNorm and the backend are the partner's. `scaffolds.records create` changed no setting.

| Group | Run | Label | Weight | Partner | Change | Adapter |
| --- | --- | --- | --- | --- | --- | --- |
| X8 | `r2a45c9e3d452` | `exp-head-scale-row-max-dk8` | `exp(s)`, row-maximum shift, `d_K` 8 | `r2739c80cc032` (E1) | `qk_head_dim: 8` | key width |
| X16 | `rfdc104924c7c` | `exp-head-scale-row-max-dk16` | `exp(s)`, row-maximum shift, `d_K` 16 | `r2739c80cc032` (E1) | `qk_head_dim: 16` | key width |
| T16 | `rcc9e0b03e692` | `fixed-m8-head-scale-dk16` | `T_8(s)`, `d_K` 16 | `ra7ee8a4b2544` | `qk_head_dim: 16` | key width |
| P8 | `r161f07127f20` | `static-m8-head-scale-dk8` | `p(s)`, `d_K` 8 | `r9c69dd7cfc8d` | `qk_head_dim: 8` | key width |
| P16 | `r576bb8758634` | `static-m8-head-scale-dk16` | `p(s)`, `d_K` 16 | `r9c69dd7cfc8d` | `qk_head_dim: 16` | key width |
| Q4 | `rd5e3ec5a4f02` | `query-m8-dk4-w-decay` | `p_t(s)`, `d_K` 4 | `r16b23893884d` | `qk_head_dim: 8 -> 4` | key width |

- **Question.** Which ingredient matters at narrow keys: the polynomial form, learned coefficients or their input
  dependence? Each width climbs a degree-eight ladder on the
  raw score, one ingredient per step: `T_8(s) = sum_(r<=8) s^r / r!`, exp's truncation with nothing learned
  (`ra7ee8a4b2544`, the degree-scaling collection's Taylor `m = 8`, best 14.218); static learned `p(s)` from that
  start (`r9c69dd7cfc8d`, 14.294); and tanh query coefficients `p_t(s)` with W decay, the
  [key-width grid](#query-coefficients-across-key-width-and-degree)'s degree-eight column (`r16b23893884d` at
  `d_K` 8, 16.854), which Q4 extends to `d_K` 4. The partners use the current canonical settings for their
  mechanism. Results: [dk_scaling/narrow_keys](results/pretraining/polynomial/dk_scaling/narrow_keys/README.md).
- **X, shifted exp.** X8 and X16 are E1 at widths 8 and 16, so the shifted exp control spans `d_K` 4-16. Without
  the shift, exp's scores at these widths reach 67 and 54, past the row maxima (about 34) beyond which FP32 head
  RMSNorm's backward departs from FP64 in the Q/K gradients
  ([validation](../../scaffolds/transformer/validation/README.md#row-maximum-shifted-exponential-2026-11-20)).
- **Kernels and GPUs.** The ladder trains on the Mosaic query-coefficient kernel, fixed and static coefficients as
  every query's equal coefficients
  ([validation](../../scaffolds/transformer/validation/README.md#mosaic-gpu-polynomial-attention-kernels-on-h100-and-b300)).
  Widths 8 and 16 are qualified on H100 and B300; width 4, added on 2026-11-20, on H100 (job 8217) and B200 (job
  8251) only
  ([validation](../../scaffolds/transformer/validation/README.md#score-prefactors-swish-and-qk-width-4-on-mosaic-2026-11-20)).
  The adapter admits exactly those: B300 has no width-4 qualification and B200 none of this kernel at widths 8 and
  16. X8 and X16 train on the shifted fused kernel, on B300 (job 8461) or H100 (job 8464, as for E1).
- **Acceptance.** The [key-width adapter](key_width_acceptance.py) pins the three ladder partners' recipes and
  initial parameters at each width (counts and SHA256 from CPU; fixed Taylor's equal the exponential's, and Q4's
  equal `z h_t(z)`'s at width 4) and requires each width's qualified GPUs. Fixed and static runs add the Mosaic query
  kernel's degree-eight cases at their own width to their GPU stage, since their shared Mosaic suite takes widths 16
  and 64; the query run's shared stage runs that kernel's whole suite. All 10 recipes (E1, S1-S3
  and these six) pass the adapter's recipe and full-shape initialization checks on CPU: every partner array of
  unchanged shape is bit-identical, and only `q_proj`, `k_proj` and the Q/K RMSNorm gains change. Every allocation
  also runs the full-recipe pilot and a fresh-process resume.
- **Time limits.** By the rule above: 1.4 times the upper H100 SXM projection plus two hours, rounded up. Before
  training, acceptance takes another 20-50 minutes.

  | Runs | Basis, hours | B200 or B300, h | H100 SXM, h | H100 PCIe, h | Limit, h |
  | --- | --- | ---: | ---: | ---: | ---: |
  | X8, X16 | these recipes without the shift, 3.06-3.09 on B300; the shift costs no time (H100 job 8464: 2.96-2.99 ms per layer shifted at widths 8 and 16, 2.96-3.02 unshifted); on `dogo`, sigmoid(s) exp(s) `rd7c9f610e9dc` 5.99 | B300 3.1 | 6.0 | 10.8 | 11 |
  | Q4 | query `m = 8` on `dogo`: `d_K` 16 `rd10c2ebe1181` 4.67 (5.16 at 64, `r698f9a157a94`); on B200, B3 (`z h_t(z)` at `d_K` 16) 4.71 | B200 4.7 | 4.7 | 8.5 | 9 |
  | T16, P8, P16 | on B300, static `m = 8` `r1c72e8860ade` 3.41 and query `m = 8` at `d_K` 8 and 32 3.21-3.29; on `dogo`, static 4.81 | B300 3.4 | 4.8 | 9.7 | 9 |

  This Mosaic kernel has not trained on B200 yet; its B200 projections take the transformed kernels', whose tiles do
  more work. H100 PCIe projections are the partners' own 8.26-9.71 h on `mastiff` (T and P) or 1.8 times H100 SXM;
  `mastiff` stays excluded, and `dogo` joins only while a placeholder holds its failing H100.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES` (never preempt lucastor). The three `d_K` 4 runs (Q4, E1,
S1) go first, at the default nice; the others wait behind them (`--nice=1000`):

```bash
submit() {  # partition, time limit, adapter, GPU types, excluded nodes, run, nice
  sbatch --parsable --partition="${1:?standard or long}" --time="$2" --nice="${7:?nice}" --gres=gpu:1 \
    --cpus-per-task=16 --mem=128G --exclude="$5" --job-name="$6" \
    --output="experiments/transformer_pp/runs/$6/training.log" --error="experiments/transformer_pp/runs/$6/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$3" \
    "experiments/transformer_pp/runs/$6/config.yaml" "$(git rev-parse HEAD)" 1 "$4"
}
# dogo's H100 at Slurm index 4 fails CUDA initialization (CLUSTERS.md): drop dogo from a list only while a placeholder
# job of ours holds that GPU.
b200=akita,dogo,mastiff,collie,samoyed,doodle,terrier  # B200 (shiba): the Mosaic kernel at d_K 4
b300=shiba,dogo,mastiff,collie,samoyed,doodle,terrier  # B300 (akita): fused exp, cuDNN softmax, Mosaic at d_K 8, 16
# First, the d_K 4 runs.
submit standard 9:00:00 key_width_acceptance B200,H100 "$b200" rd5e3ec5a4f02 0  # Q4
submit long 11:00:00 key_width_acceptance B300,H100 "$b300" r2739c80cc032 0     # E1
submit long 9:00:00 key_width_acceptance B300,H100 "$b300" reaca8ac9420c 0      # S1
# Then the rest, behind every d_K 4 run.
for run in r2a45c9e3d452 rfdc104924c7c; do                                      # X8, X16
  submit long 11:00:00 key_width_acceptance B300,H100 "$b300" "$run" 1000
done
for run in rcc9e0b03e692 r161f07127f20 r576bb8758634 r6f65dc73550a r328466965c2b; do  # T16, P8, P16, S2, S3
  submit long 9:00:00 key_width_acceptance B300,H100 "$b300" "$run" 1000
done
```

### Max-abs head RMSNorm at Q/K widths 4 and 8

Four narrow-key runs with head RMSNorm's max-abs prescale (`model.attention_head_rms_prescale: max_abs`), the same
function whose FP32 gradient is exact at any output scale. At these widths head outputs pass an RMS of about 9e14,
beyond which the plain FP32 backward loses the term that removes the gradient's component along a head's output
([measurement](../../scaffolds/transformer/validation/README.md#head-rmsnorm-backward-at-run-checkpoints-2026-11-20)).

| Run | Label | Kernel | Partner | Recipe change | Adapter |
| --- | --- | --- | --- | --- | --- |
| `rabfbab32a594` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk4-max-abs-head-rms` | `z h_t(z)`, `d_K` 4 | `r841f35a24241` | `qk_head_dim: 4`, `attention_head_rms_prescale: max_abs` | key width |
| `r1eaa4a4c3c77` | `fixed-m8-head-scale-dk4-max-abs-head-rms` | `T_8(s)`, `d_K` 4 | `ra7ee8a4b2544` | `qk_head_dim: 4`, `attention_head_rms_prescale: max_abs` | key width |
| `r5e540d8620b1` | `fixed-m8-head-scale-dk8-max-abs-head-rms` | `T_8(s)`, `d_K` 8 | `ra7ee8a4b2544` | `qk_head_dim: 8`, `attention_head_rms_prescale: max_abs` | key width |
| `r99b1eebb5254` | `static-m8-head-scale-dk4-max-abs-head-rms` | `p(s)`, `d_K` 4 | `r9c69dd7cfc8d` | `qk_head_dim: 4`, `attention_head_rms_prescale: max_abs` | key width |

Home cluster Kennel. The [key-width adapter](key_width_acceptance.py) compares a run with its partner without the
prescale, as every adapter does (`scaffolds.transformer.acceptance.comparison_recipe`), and keeps its pins: the option
adds no parameter. Both kernels are qualified at width 4 on H100 and B200 and train at 1.3 to 1.6 s per update on
B200 (2.7 to 3.4 h), so a 9-hour limit covers H100 SXM (4.8 h) with acceptance's two-hour reserve. Submit from the study's worktree after committing the frozen execution set, the SoS run first:

```bash
submit() {  # partition, time limit, excluded nodes, run, nice
  sbatch --parsable --partition="${1:?standard or long}" --time="$2" --nice="${5:?nice}" --gres=gpu:1 \
    --cpus-per-task=16 --mem=128G --exclude="$3" --job-name="$4" \
    --output="experiments/transformer_pp/runs/$4/training.log" --error="experiments/transformer_pp/runs/$4/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.key_width_acceptance \
    "experiments/transformer_pp/runs/$4/config.yaml" "$(git rev-parse HEAD)" 1 B200,H100
}
# dogo's H100 at Slurm index 4 fails CUDA initialization (CLUSTERS.md): drop dogo from the list only while a placeholder
# job of ours holds that GPU.
b200=akita,dogo,mastiff,collie,samoyed,doodle,terrier
submit standard 9:00:00 "$b200" rabfbab32a594 0
submit standard 9:00:00 "$b200" r1eaa4a4c3c77 0
```

`r5e540d8620b1`, `T_8(s)` at `d_K` 8, takes the kernel's width-8 qualification, H100 and B300; a 9-hour limit covers
H100 SXM (4.8 h) with acceptance's two-hour reserve:

```bash
sbatch --parsable --partition=long --time=9:00:00 --nice=0 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --exclude=shiba,mastiff,collie,samoyed,doodle,terrier --job-name=r5e540d8620b1 \
  --output=experiments/transformer_pp/runs/r5e540d8620b1/training.log \
  --error=experiments/transformer_pp/runs/r5e540d8620b1/training.log \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.key_width_acceptance \
  experiments/transformer_pp/runs/r5e540d8620b1/config.yaml "$(git rev-parse HEAD)" 1 B300,H100
```

`r99b1eebb5254`, static `p(s)` at `d_K` 4, takes the width-4 kernel's GPUs (H100 or B200) and the same 9-hour
limit:

```bash
sbatch --parsable --partition=standard --time=9:00:00 --nice=0 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --exclude=akita,dogo,mastiff,collie,samoyed,doodle,terrier --job-name=r99b1eebb5254 \
  --output=experiments/transformer_pp/runs/r99b1eebb5254/training.log \
  --error=experiments/transformer_pp/runs/r99b1eebb5254/training.log \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.key_width_acceptance \
  experiments/transformer_pp/runs/r99b1eebb5254/config.yaml "$(git rev-parse HEAD)" 1 B200,H100
```


### Parts of the softplus-SoS kernel at key width four

Two runs take `z h_t(z)` at `d_K` 4 (`rabfbab32a594`) apart: `r8dca728e7c99` (`h_t(z)`, without the prefactor `z`)
and `reea3d6436271` (`h_t(s)`, without the softplus too). Each is its `d_K` 64 partner, `r41a4c74c5f58` and
`reeefbcc19abf`, at width 4 with the max-abs prescale; the raw-score partner also takes the study's gradient-event
capture. The [key-width adapter](key_width_acceptance.py) checks them and runs `h_t(z)`'s width-4 cases in
`test_mosaic_softplus_sos.py`; both kernels are qualified at width 4 on B200 and H100
([comparison](results/pretraining/polynomial/dk_scaling/narrow_keys/README.md#the-parts-of-z-h_tz-at-d_k-4)).
Home cluster Kennel. The `d_K` 4 SoS runs trained at 1.3 to 1.6 s per update on B200, so a 6-hour limit leaves
acceptance's two-hour reserve; dogo stays excluded while no placeholder holds its faulty H100. Submit from this
worktree after committing the frozen execution set:

```bash
for run in r8dca728e7c99 reea3d6436271; do
  sbatch --parsable --partition=standard,long --time=6:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=akita,collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.key_width_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200,H100
done
```


### Degree-sixteen SoS core with the softplus prefactor at key width four

`r2e7f5617fdf2` is `z h_t(z)` at `d_K` 4 (`rabfbab32a594`) with a degree-sixteen core (total seventeen), evaluated
in units of each row's largest power (`attention_polynomial_shift: row_power`) on its fused kernel: the Mosaic
kernels stop at degree twelve, and `z^17` overflows FP32 at the scores width 4 reaches
([comparison](results/pretraining/polynomial/dk_scaling/narrow_keys/README.md#the-parts-of-z-h_tz-at-d_k-4),
[kernel](../../scaffolds/transformer/validation/README.md#row-power-shifted-query-polynomials-2026-11-21)).
The [adapter](shifted_sos_acceptance.py) derives the recipe and requires the fused backend. Home cluster Kennel.
At about 3.6 s per update on B200 the run takes about 8 h, so a 12-hour limit leaves acceptance's two-hour reserve;
dogo stays excluded while no placeholder holds its faulty H100:

```sh
run=r2e7f5617fdf2
d="experiments/transformer_pp/runs/$run"
sbatch --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=12:00:00 \
  --exclude=collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$run" \
  --output="$d/training.log" --error="$d/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.shifted_sos_acceptance \
  "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300
```

### Degree sixteen for the query polynomial and fixed Taylor at key width four

`raec1c513a51b` is the tanh query polynomial `p_t(s)` at `d_K` 4 (`rd5e3ec5a4f02`) at degree sixteen, and
`rca649583af62` fixed Taylor at `d_K` 4 (`r1eaa4a4c3c77`) as `T_16(s)`. Both are evaluated in units of each row's
largest power (`attention_polynomial_shift: row_power`) on its fused kernel, with head RMSNorm's max-abs prescale,
which the query partner predates: the Mosaic kernels stop at degree twelve, and `s^16` overflows FP32 at the scores
width 4 reaches ([kernel](../../scaffolds/transformer/validation/README.md#row-power-shifted-query-polynomials-2026-11-21)).
The [adapter](shifted_polynomial_acceptance.py) derives both recipes and requires the fused backend; acceptance runs
the shifted kernel's GPU cases for each coefficient source on the allocated GPU. Home cluster Kennel. At about 3.6 s
per update on B200, as the degree-sixteen SoS run, a run takes about 8 h; a 14-hour limit leaves acceptance's
two-hour reserve and room for a slower B300. dogo stays excluded while no placeholder holds its faulty H100
([results](results/pretraining/polynomial/dk_scaling/dk4/pure_tanh_prefactors/README.md)):

```sh
for run in raec1c513a51b rca649583af62; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=14:00:00 \
    --exclude=collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$run" \
    --output="$d/training.log" --error="$d/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.shifted_polynomial_acceptance \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300
done
```

### Pure tanh coefficients with softplus and exp prefactors at key width four

Six runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-22 on Kennel: at `d_K` 4, with QK
RMSNorm (per-head scale) and RoPE, the weight `P_t(s)`, `softplus(s) P_t(s)` or `e^s P_t(s)` of the signed score `s`
at degrees 8 and 16, with every power 0..m and

`P_t(s) = sum_r tanh(w_r^T x_hat_t + beta_r) / r! s^r`,

`x_hat_t` the raw attention-block input at unit L2 norm, which only the coefficient projection sees. `w_r` start at zero
and every `beta_r` at atanh(1/2), so each coefficient starts at 0.5/r!, half the degree-m Taylor coefficient of exp,
where tanh' = 3/4. Each recipe is the degree-eight tanh query run at `d_K` 4 (`rd5e3ec5a4f02`) with these settings, the
degree and the prefactor (`pure_tanh_prefactor_acceptance.CHANGES`); the base learning rate applies at every order
(the 1/r! gives the degree scaling), weight decay 0.1 to `w_r` and none to `beta_r`, and seed 42, data order and
schedule are the partner's. [Results](results/pretraining/polynomial/dk_scaling/dk4/pure_tanh_prefactors/README.md).

| Run | Label | Weight | `m` |
| --- | --- | --- | ---: |
| `rfd18b16513a0` | `query-pure-tanh-m8-dk4` | `P_t(s)` | 8 |
| `rfd16ec25202a` | `query-pure-tanh-m16-dk4` | `P_t(s)` | 16 |
| `rfa8c0b2f748f` | `softplus-times-query-pure-tanh-m8-dk4` | `softplus(s) P_t(s)` | 8 |
| `r1a0e7b80c588` | `softplus-times-query-pure-tanh-m16-dk4` | `softplus(s) P_t(s)` | 16 |
| `r6621b4589a3b` | `exp-times-query-pure-tanh-m8-dk4` | `e^s P_t(s)` | 8 |
| `rf51ad9acc005` | `exp-times-query-pure-tanh-m16-dk4` | `e^s P_t(s)` | 16 |

- **Kernel.** All six train on the row-power shifted fused kernel
  ([validation](../../scaffolds/transformer/validation/README.md#row-power-shifted-query-polynomials-2026-11-21)) with
  head RMSNorm's max-abs prescale. With a prefactor it evaluates each key in units of its own bound
  `log f(s) + m log max(1, |s|)`, the row in units of the largest: the prefactors suppress the far negative keys, which
  would otherwise set the row's units and underflow the keys that carry the weight. At degree 8 the Mosaic kernels
  would do without the shift, but `e^s` overflows FP32 at the scores width 4 reaches and they take no pure tanh inner
  bias; one kernel for the six leaves the weight the only difference.
- **Acceptance.** The [adapter](pure_tanh_prefactor_acceptance.py) derives the six recipes from the pinned partner and
  requires the fused backend on a B200 or B300. Its GPU stage runs the shifted kernel's cases on the allocated GPU,
  not the coefficient forms' Mosaic case, which these runs never train on and which skips on a B200; its
  initialization check compares the backbone with a softmax control that drops the inner bias and its start.
  The kernel's cases for these weights passed on a B200 (jobs 11158 and 11167).
- **Time limits.** One attention layer's forward and backward at the 16 x 2,048-token micro-batch took, on a B200
  (job 11167), 7.1 / 18.0 / 10.8 ms (`P_t`, softplus, exp) at degree 8 and 9.4 / 25.9 / 17.6 ms at degree 16. With 240
  such calls per update and 0.75 s for the rest of an update (the degree-sixteen query run's 3.0 s on a B300 less its
  attention), plus 5% for validations and checkpoints, the projections are 5.4, 6.6, 11.2, 15.5, 7.4 and 11.0 hours in
  the table's order; the limits are 1.4 times the projection plus acceptance's two-hour reserve, rounded up, at most
  24 hours.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`; dogo stays excluded while no placeholder holds its faulty H100.
The longest takes the free `standard` slot:

```sh
submit() {  # partition, time limit, run
  d="experiments/transformer_pp/runs/$3"
  sbatch --parsable --partition="$1" --time="$2" --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$3" \
    --output="$d/training.log" --error="$d/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.pure_tanh_prefactor_acceptance \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300
}
submit standard 24:00:00 r1a0e7b80c588  # softplus, m = 16
submit long 18:00:00 rf51ad9acc005      # exp, m = 16
submit long 18:00:00 rfa8c0b2f748f      # softplus, m = 8
submit long 13:00:00 r6621b4589a3b      # exp, m = 8
submit long 12:00:00 rfd16ec25202a      # P, m = 16
submit long 10:00:00 rfd18b16513a0      # P, m = 8
```

### Pure tanh coefficients at key width 64

Three runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-23 on ORCD: the pure tanh query
coefficients of the Q/K width 4 runs above at `d_K` 64, degrees 8 and 16, and the degree-sixteen tanh query polynomial
`b + a tanh(w^T x_t)`, their affine counterpart, which `d_K` 64 did not have. Each is the degree-eight tanh query + W decay
run at `d_K` 64 (`r25fffc16c2f3`, the pure tanh m = 8 run's control) at its degree.
[Results](results/pretraining/polynomial/dk_scaling/dk4/pure_tanh_prefactors/README.md#runs-at-d_k-64).

| Run | Label | Coefficients | `m` |
| --- | --- | --- | ---: |
| `re0af7abe427b` | `query-pure-tanh-m8-dk64` | `tanh(w_r^T x_hat_t + beta_r) / r!` | 8 |
| `rcb74ec29ab5f` | `query-pure-tanh-m16-dk64` | `tanh(w_r^T x_hat_t + beta_r) / r!` | 16 |
| `rbb09d696a5b0` | `query-m16-dk64-w-decay` | `b + a tanh(w^T x_t)`, the partner's | 16 |

- **Recipe.** All three train on the row-power shifted fused kernel with head RMSNorm's max-abs prescale: the Mosaic
  kernels stop at degree twelve and take no inner bias. The pure tanh runs also take `pure_tanh_prefactor_acceptance.CHANGES`
  (every order from the raw attention-block input at unit L2 norm, W at zero, every `beta_r` at atanh(1/2)). The
  optimizer (the base learning rate at every order, weight decay 0.1 on W), seed, data order and schedule are the
  partner's. The recipes read ORCD's copies of the dataset manifests (`/home/rafah/projects/ofm/datasets/fineweb_12b`),
  which hash as the partner's.
- **Kernel at width 64.** The shifted kernel was tuned and qualified at Q/K width 4 on a B200. On an ORCD H200
  (`validation/qualify_shifted_polynomial_width.sbatch`) its width-64 cases (`tests/test_shifted_polynomial_key_width.py`)
  run the fused programs against FP64 at degrees 8 and 16 with scores to about 20, and the fused pure tanh and tanh
  query models against the blocked reference's, beside the module's own GPU cases: all pass (job 30217370), the
  largest errors within 9.4e-6 (output) and 2.7e-5 (gradients) of each reference's largest entry
  ([validation](../../scaffolds/transformer/validation/README.md#row-power-shifted-query-polynomials-2026-11-21)).
- **Time.** One attention layer's forward and backward at the 16 x 2,048-token micro-batch took 10.9 ms at degree 8
  and 14.7 ms at degree 16 on the H200, so the 240 such calls of an update take about 2.6 and 3.5 s; acceptance's
  pilot projects each run against ORCD's 48-hour horizon.
- **Acceptance.** The [adapter](pure_tanh_dk64_acceptance.py) derives the three recipes from the pinned partner,
  accepts another cluster's manifest copies by their bytes, requires the fused backend on an H100 or H200, and adds the
  width-64 cases to the CPU and GPU stages, so each run qualifies the kernel on its allocated GPU. Home cluster ORCD.

Submit from the study's worktree root after committing the frozen execution set; `orcd.sbatch` requeues each run
before its time limit and after preemption:

```sh
for run in re0af7abe427b rcb74ec29ab5f rbb09d696a5b0; do
  sbatch --parsable --job-name="$run" --output="experiments/transformer_pp/runs/$run/training.log" \
    --gres=gpu:h200:1 --exclude=node3009,node3209,node2900,node1708,node1709,node4508,node2801,node3409 \
    scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.pure_tanh_dk64_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 H200
done
```

### Exponential prefactor on softplus query SoS at key width four

On Kennel, compare `exp(s) h_t(z)` to `z h_t(z)` at each learning rate, where `z = softplus(s)`.
The [acceptance adapter](exp_prefactor_sos_lr_acceptance.py) pins each control's full recipe.
Both variants use the degree-sixteen SoS core with per-head query factors generated by
`b_j + a_j tanh(W_j^T x_t)`. Both use QK RMSNorm with a per-head score scale, RoPE, W decay,
seed 42 and 7,570 updates. The control encodes its extra `z` as an input power.
The exponential variant multiplies the core by the exponential of the raw score. The fused kernel
evaluates the product in units of a common scale per causal row before head RMSNorm.
The three peak/floor pairs are 0.001/0.0001, 0.002/0.0002 and 0.004/0.0004.
[Results](results/pretraining/polynomial/dk_scaling/dk4/narrow_exp_prefactor_sos/README.md).

| Learning rate | Exponential prefactor | Softplus-prefactor control |
| ---: | --- | --- |
| 1× | `r84d89a108626` | `r2e7f5617fdf2` |
| 2× | `r7dc85aaf9bda` | `rd5cc0aec9712` |
| 4× | `r8609e3605f85` | `rdc43b5c9d2d0` |

Submit from the experiment worktree on Kennel. Each job runs acceptance on its allocated GPU before training.

```sh
for run in r84d89a108626 r7dc85aaf9bda r8609e3605f85; do
  dir="experiments/transformer_pp/runs/$run"
  sbatch --partition=long --time=24:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$run" \
    --output="$dir/training.log" --error="$dir/training.log" scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.exp_prefactor_sos_lr_acceptance "$dir/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300
done
```

### Learning rate at key width four

Twenty-four runs at the reference shape and 1x budget (7,570 updates) on Kennel: half and double requested 2026-11-22,
four times 2026-11-23, eight times for `z h_t(z)`, the eight `d_K` 64 runs and the three degree-eight core runs
below 2026-11-24, and three, five and six times for the exponential and `z h_t(z)` 2026-11-28. At `d_K` 4 the exponential (`r2739c80cc032`, best
19.190) and `z h_t(z)`, `z = softplus(s)`, with a degree-sixteen query SoS core (`r2e7f5617fdf2`, best 19.192) tie,
both with gradients that stay under the clip after warmup. The recipe's learning rate was tuned at `d_K` 64, so each
trains again at half, double and four times its schedule, and `z h_t(z)`, which still improved at four times, at
eight: is that rate the best one for either kernel at `d_K` 4, and does the tie hold at each kernel's best rate?
Three, five and six times then bracket each kernel's best (double for the exponential, four times for `z h_t(z)`).
`z h_t(z)` with a degree-eight core (`rabfbab32a594`, best 19.463) trains at double, four and eight times: does the
lower degree gain from the larger rates as the degree-sixteen core did?
At `d_K` 64 the degree-eight SoS core under a prefactor of the raw score, `f(s) h_t(s)` for `f` = exp, softplus and
sigmoid (`r6525664e6696`, 14.089; `r41662adb22fa`, 14.097; `r8f56a5b7e525`, 14.148), trains at double and four
times: its softplus-input counterparts were slightly better at the recipe's rate (`raeaa47865867` `e^s h_t(z)`,
14.067; `r841f35a24241` `z h_t(z)`, 14.095), the sigmoid one worse (`r5d578a29f080`, 14.271); does that carry over?
At `d_K` 64 the exponential (`r6a76e7fbde45`, 14.257) and `z h_t(z)` with a degree-eight core (`r841f35a24241`) also
train at half the rate, below the recipe's, where 3e-4 was 6.5-8.5% worse at degree four (diagnostic notes).
[Results](results/pretraining/polynomial/dk_scaling/learning_rate/README.md).

| Run | Label | Kernel | Peak, floor rate | Partner |
| --- | --- | --- | --- | --- |
| `r03217591054b` | `exp-head-scale-row-max-dk4-lr-half` | `exp(s)` | 5e-4, 5e-5 | `r2739c80cc032` |
| `rcc51ed9dbca8` | `exp-head-scale-row-max-dk4-lr-double` | `exp(s)` | 2e-3, 2e-4 | `r2739c80cc032` |
| `r1934bca84bd4` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-half` | `z h_t(z)`, core 16 | 5e-4, 5e-5 | `r2e7f5617fdf2` |
| `rd5cc0aec9712` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-double` | `z h_t(z)`, core 16 | 2e-3, 2e-4 | `r2e7f5617fdf2` |
| `r1ff405fe0926` | `exp-head-scale-row-max-dk4-lr-quadruple` | `exp(s)` | 4e-3, 4e-4 | `r2739c80cc032` |
| `rdc43b5c9d2d0` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-quadruple` | `z h_t(z)`, core 16 | 4e-3, 4e-4 | `r2e7f5617fdf2` |
| `rda43ee639e0a` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-octuple` | `z h_t(z)`, core 16 | 8e-3, 8e-4 | `r2e7f5617fdf2` |
| `r57fa34df51d2` | `exp-head-scale-row-max-dk4-lr-triple` | `exp(s)` | 3e-3, 3e-4 | `r2739c80cc032` |
| `r73c86839450f` | `exp-head-scale-row-max-dk4-lr-quintuple` | `exp(s)` | 5e-3, 5e-4 | `r2739c80cc032` |
| `r9bb10a10547d` | `exp-head-scale-row-max-dk4-lr-sextuple` | `exp(s)` | 6e-3, 6e-4 | `r2739c80cc032` |
| `r533793a0833f` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-triple` | `z h_t(z)`, core 16 | 3e-3, 3e-4 | `r2e7f5617fdf2` |
| `r24629147e7fe` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-quintuple` | `z h_t(z)`, core 16 | 5e-3, 5e-4 | `r2e7f5617fdf2` |
| `r60b2eb520c6b` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-sextuple` | `z h_t(z)`, core 16 | 6e-3, 6e-4 | `r2e7f5617fdf2` |
| `r76b9aa49fe23` | `query-sos-m8-exp-prefactor-raw-input-w-decay-lr-double` | `exp(s) h_t(s)`, `d_K` 64 | 2e-3, 2e-4 | `r6525664e6696` |
| `rbf850552cbba` | `query-sos-m8-exp-prefactor-raw-input-w-decay-lr-quadruple` | `exp(s) h_t(s)`, `d_K` 64 | 4e-3, 4e-4 | `r6525664e6696` |
| `rf93d2b71f731` | `query-sos-m8-softplus-prefactor-raw-input-w-decay-lr-double` | `softplus(s) h_t(s)`, `d_K` 64 | 2e-3, 2e-4 | `r41662adb22fa` |
| `rb418110c763c` | `query-sos-m8-softplus-prefactor-raw-input-w-decay-lr-quadruple` | `softplus(s) h_t(s)`, `d_K` 64 | 4e-3, 4e-4 | `r41662adb22fa` |
| `r7d7504df667b` | `query-sos-m8-sigmoid-prefactor-raw-input-w-decay-lr-double` | `sigmoid(s) h_t(s)`, `d_K` 64 | 2e-3, 2e-4 | `r8f56a5b7e525` |
| `rb6eeed222062` | `query-sos-m8-sigmoid-prefactor-raw-input-w-decay-lr-quadruple` | `sigmoid(s) h_t(s)`, `d_K` 64 | 4e-3, 4e-4 | `r8f56a5b7e525` |
| `rc44dc19a9972` | `exp-head-scale-row-max-lr-half` | `exp(s)`, `d_K` 64 | 5e-4, 5e-5 | `r6a76e7fbde45` |
| `rd1baa331563c` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-lr-half` | `z h_t(z)`, core 8, `d_K` 64 | 5e-4, 5e-5 | `r841f35a24241` |
| `rfc577a90377d` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk4-lr-double` | `z h_t(z)`, core 8 | 2e-3, 2e-4 | `rabfbab32a594` |
| `r9814496cc661` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk4-lr-quadruple` | `z h_t(z)`, core 8 | 4e-3, 4e-4 | `rabfbab32a594` |
| `r7cbb2c7ca07d` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk4-lr-octuple` | `z h_t(z)`, core 8 | 8e-3, 8e-4 | `rabfbab32a594` |

- **Recipe.** Each run is its partner's recipe with `optim.learning_rate` and `optim.min_learning_rate` multiplied
  by 0.5, 2, 3, 4, 5 or 6, or 8 for `z h_t(z)` (2, 4 or 8 with the degree-eight core), and at `d_K` 64 by 2 or 4 for the prefactors and 0.5 for the exponential and
  `z h_t(z)` (the partners train at 1e-3 and 1e-4). The 455-update warmup, cosine horizon, clipping at 1.0, weight
  decay, seed 42, data order and every model setting are the partner's, so a run starts from its partner's
  parameters. The exponential and `d_K` 64 runs also take head RMSNorm's max-abs prescale, as every new run does:
  the same function as their partners' plain arithmetic, which `z h_t(z)` at `d_K` 4 already has; the exponential at
  `d_K` 64 also takes the row-maximum shift, the same function again.
- **Acceptance.** The [adapter](learning_rate_acceptance.py) pins both partners and admits their recipes at each
  partner's scales alone. Each run qualifies through its partner's adapter on the recipe at the partner's rate (tests,
  backend, initialization pins): the exponential on a B300 or H100, `z h_t(z)` on a B200 or B300 (with the
  degree-eight core through the [key-width adapter](key_width_acceptance.py), on the Mosaic `query_softplus` kernels,
  on a B200 or H100), and the `d_K` 64
  runs through the [softplus SoS adapter](softplus_sos_acceptance.py) on the Mosaic `query_times_<f>` and
  `query_softplus` kernels, on an H100 or B200; the exponential at `d_K` 64 through the shared acceptance, its initial
  parameters checked against its partner's, on the fused kernel on a B300 or H100.
- **Time limits.** The exponential partner trained in 2.9 h on a B300 and `z h_t(z)` in 7.8 h (3.6 s per update on
  a B200); 8 and 12 hours leave acceptance's two-hour reserve. The `d_K` 64 runs take their partners' 13 hours
  ([score prefactors](#score-prefactors-swish-and-narrow-keys)): about 6 h on a B200; `z h_t(z)` at `d_K` 64 its 12
  hours (5.25-5.58 h on a B200), and the exponential at `d_K` 64 8 hours (about 3 h on a B300). The degree-eight
  core at `d_K` 4 took 4.7 h on a B200 (2.2 s per update): 9 hours.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`; dogo stays excluded while no placeholder holds its faulty H100:

```sh
submit() {  # partition, time limit, GPU types, excluded nodes, run, further sbatch option
  d="experiments/transformer_pp/runs/$5"
  sbatch --parsable --partition="$1" --time="$2" --gres=gpu:1 --cpus-per-task=16 --mem=128G --exclude="$4" $6 \
    --job-name="$5" --output="$d/training.log" --error="$d/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.learning_rate_acceptance \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 "$3"
}
b300=shiba,dogo,mastiff,collie,samoyed,doodle,terrier  # the fused exponential: B300 (akita)
blackwell=dogo,mastiff,collie,samoyed,doodle,terrier   # the row-power shifted kernel: B200 or B300
submit long 12:00:00 B200,B300 "$blackwell" r1934bca84bd4  # z h_t(z), half
submit long 12:00:00 B200,B300 "$blackwell" rd5cc0aec9712  # z h_t(z), double
submit long 8:00:00 B300,H100 "$b300" r03217591054b        # exp, half
submit long 8:00:00 B300,H100 "$b300" rcc51ed9dbca8        # exp, double
# Four times, within the standard allowance and with both Blackwell nodes full: z h_t(z) takes the B200 that job
# 11991 (r70e98e1944d5) frees on shiba, and the exponential stays held until akita shows a free B300, so that
# neither evicts a long job.
b200=akita,dogo,mastiff,collie,samoyed,doodle,terrier
submit standard 12:00:00 B200,B300 "$b200" rdc43b5c9d2d0 --dependency=afterany:11991  # z h_t(z), four times
submit standard 8:00:00 B300,H100 "$b300" r1ff405fe0926 --hold                        # exp, four times
# Eight times for z h_t(z), within the standard allowance, on the first free B200 or B300:
submit standard,long 12:00:00 B200,B300 "$blackwell" rda43ee639e0a                # z h_t(z), eight times
# The d_K 64 prefactor runs on the Mosaic transformed kernels: B200 (shiba) or H100 (dogo, excluded as above).
for run in r76b9aa49fe23 rbf850552cbba rf93d2b71f731 rb418110c763c r7d7504df667b rb6eeed222062; do
  submit standard,long 13:00:00 B200,H100 "$blackwell,akita" "$run"
done
# Half the rate at d_K 64: the exponential on a B300 (akita), z h_t(z) on a B200 (shiba).
submit standard,long 8:00:00 B300,H100 "$b300" rc44dc19a9972
submit standard,long 12:00:00 B200,H100 "$blackwell,akita" rd1baa331563c
# The degree-eight core at d_K 4 on the Mosaic query_softplus kernels: B200 (shiba) or H100 (dogo, excluded as above).
for run in rfc577a90377d r9814496cc661 r7cbb2c7ca07d; do
  submit standard,long 9:00:00 B200,H100 "$blackwell,akita" "$run"
done
# Three, five and six times at d_K 4, with the 620.70.06 driver libraries on the library path while shiba's kernel
# module and libraries differ (CLUSTERS.md; on akita the override changes nothing):
override="--nice=10 --export=ALL,LD_LIBRARY_PATH=/data/cl/u/rafah/home/.cache/nvidia-driver-libs/620.70.06"
for run in r57fa34df51d2 r73c86839450f r9bb10a10547d; do
  submit standard,long 8:00:00 B300,H100 "$b300" "$run" "$override"         # exp
done
for run in r533793a0833f r24629147e7fe r60b2eb520c6b; do
  submit standard,long 12:00:00 B200,B300 "$blackwell" "$run" "$override"   # z h_t(z), core 16
done
```

### Learning rate at key width eight

Eight runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-29 on Kennel. At `d_K` 4 every
kernel's best rate is above the recipe's (exp three times, `z h_t(z)` four times;
[above](#learning-rate-at-key-width-four)), and at `d_K` 64 the recipe's rate is about right: where does `d_K` 8
fall? Exp (`r2a45c9e3d452`, 16.397) and `z h_t(z)` with a degree-eight core (`r8d6683db38a8`, 16.309) train at
double, four and six times their schedule's rate, and the tanh query polynomial of degree eight (`r16b23893884d`,
16.854) at double and four times. [Results](results/pretraining/polynomial/dk_scaling/learning_rate/README.md#runs-at-d_k-8).

| Run | Label | Kernel | Peak, floor rate | Partner |
| --- | --- | --- | --- | --- |
| `r6cea37aad81e` | `exp-head-scale-row-max-dk8-lr-double` | `exp(s)` | 2e-3, 2e-4 | `r2a45c9e3d452` |
| `rfd92f4be46ec` | `exp-head-scale-row-max-dk8-lr-quadruple` | `exp(s)` | 4e-3, 4e-4 | `r2a45c9e3d452` |
| `r9d99690af357` | `query-m8-dk8-w-decay-lr-double` | `p_t(s)`, degree 8 | 2e-3, 2e-4 | `r16b23893884d` |
| `rbc9944155b5b` | `query-m8-dk8-w-decay-lr-quadruple` | `p_t(s)`, degree 8 | 4e-3, 4e-4 | `r16b23893884d` |
| `r1cd3b7e43ef2` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk8-lr-double` | `z h_t(z)`, core 8 | 2e-3, 2e-4 | `r8d6683db38a8` |
| `r2b15a152d0d6` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk8-lr-quadruple` | `z h_t(z)`, core 8 | 4e-3, 4e-4 | `r8d6683db38a8` |
| `re276eca43961` | `exp-head-scale-row-max-dk8-lr-sextuple` | `exp(s)` | 6e-3, 6e-4 | `r2a45c9e3d452` |
| `r5f604687cef1` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-dk8-lr-sextuple` | `z h_t(z)`, core 8 | 6e-3, 6e-4 | `r8d6683db38a8` |

- **Recipe.** Each run is its partner's recipe with the peak and floor rates multiplied and head RMSNorm's max-abs
  prescale, the same function as its partner's plain arithmetic. Every run starts from its partner's parameters.
- **Kernels.** Each its partner's: the fused exponential with the row-maximum shift and the Mosaic query kernel on an
  H100 or B300; the Mosaic `query_softplus` kernel on an H100 or B200.
- **Acceptance.** The [adapter](narrow_key_learning_rate_acceptance.py) pins the three partners, admits each kernel's
  scales alone, checks every initial array against the partner's and adds the key-width adapter's GPU cases.
- **Time limits.** The partners trained in 3.1 h (exp), 3.2 h (the query polynomial, both on a B300) and 5.1 h
  (`z h_t(z)`, on an H100): 8, 8 and 12 hours leave acceptance's two-hour reserve.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`; dogo stays excluded while no placeholder holds its faulty H100,
and the jobs carry the [driver-library override](../../CLUSTERS.md) while shiba's kernel module and libraries differ:

```sh
override="--nice=10 --export=ALL,LD_LIBRARY_PATH=/data/cl/u/rafah/home/.cache/nvidia-driver-libs/620.70.06"
submit() {  # time limit, GPU types, excluded nodes, run
  d="experiments/transformer_pp/runs/$4"
  sbatch --parsable --partition=standard,long --time="$1" --gres=gpu:1 --cpus-per-task=16 --mem=128G --exclude="$3" \
    $override --job-name="$4" --output="$d/training.log" --error="$d/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.narrow_key_learning_rate_acceptance \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 "$2"
}
b300=shiba,dogo,mastiff,collie,samoyed,doodle,terrier  # exp and the query polynomial: B300 (akita)
b200=akita,dogo,mastiff,collie,samoyed,doodle,terrier  # the softplus SoS kernels: B200 (shiba)
for run in r6cea37aad81e rfd92f4be46ec re276eca43961 r9d99690af357 rbc9944155b5b; do
  submit 8:00:00 B300,H100 "$b300" "$run"
done
for run in r1cd3b7e43ef2 r2b15a152d0d6 r5f604687cef1; do submit 12:00:00 B200,H100 "$b200" "$run"; done
```

### Degree-sixteen `z h_t(z)` at key width eight

Two runs, requested 2026-11-30 on Kennel. At `d_K` 4 the degree-sixteen SoS core leads exp's best by 1.9% where the
degree-eight core ties it, and at `d_K` 8 no degree-eight polynomial beats exp's best (15.949 at six times;
[results](results/pretraining/polynomial/dk_scaling/learning_rate/README.md)): does the degree-sixteen core? It is `z h_t(z)`'s width-8 recipe
(`r8d6683db38a8`) at total degree seventeen on the row-power shifted fused kernel, as `r2e7f5617fdf2`'s is at width 4,
at four and six times the rate.

| Run | Label | Peak, floor rate |
| --- | --- | --- |
| `rdffb062813dc` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk8-lr-quadruple` | 4e-3, 4e-4 |
| `r4456122bbec0` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk8-lr-sextuple` | 6e-3, 6e-4 |

- **Initialization.** Every array starts as the partner's, bit for bit, but the core's three generator arrays, which
  take degree seventeen and start at the Taylor factorization (amplitude 0, bias 1).
- **Acceptance.** The [adapter](narrow_key_learning_rate_acceptance.py) adds the shifted kernel's width-8 cases
  (`test_shifted_polynomial_key_width.py`: the kernel against FP64 at degree seventeen on `z`, and the fused SoS model
  against the blocked one) to shared acceptance's.
- **GPUs and time.** The kernel trains on a B200 or B300; at width 4 degree seventeen took 4.0 s per update on a B200
  and 5.5 s on a B300, so 20 hours leave acceptance's reserve.
- [Results](results/pretraining/polynomial/dk_scaling/learning_rate/README.md#runs-at-d_k-8).

Submit as the [sweep](#learning-rate-at-key-width-eight) does:

```sh
for run in rdffb062813dc r4456122bbec0; do
  submit 20:00:00 B200,B300 dogo,mastiff,collie,samoyed,doodle,terrier "$run"
done
```

### Prefactors of the raw score on the query polynomial at key width 64

Two runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-24 on Kennel: the degree-eight tanh
query polynomial (`r25fffc16c2f3`, best 14.323) with `W = f(s) p_t(s)` over the whole score range, `f` = exp or
softplus of the raw score. The split-score query runs apply `e^s` to negative scores alone; on the degree-eight SoS
core, `e^s` over the whole range (`r6525664e6696`, 14.089) beat every such split (14.196-14.205), which tied the plain
core (14.196). Do the query polynomial's splits (14.258 and below) trail its whole-range prefactors the same way?
[Results](results/pretraining/parametrizations/prefactors/raw_score_prefactors/README.md).

| Run | Label | Kernel | Partner |
| --- | --- | --- | --- |
| `rdb8deaab4c91` | `query-m8-exp-prefactor-raw-input-w-decay` | `exp(s) p_t(s)` | `r25fffc16c2f3` |
| `r7aa6c853dafd` | `query-m8-softplus-prefactor-raw-input-w-decay` | `softplus(s) p_t(s)` | `r25fffc16c2f3` |

- **Recipe.** The partner's recipe with `model.attention_score_prefactor`, head RMSNorm's max-abs prescale and
  gradient-event capture, as every new run takes them; the prefactor adds no parameter, so each run starts from the
  partner's parameters.
- **Acceptance.** The [adapter](query_prefactor_acceptance.py) pins the partner, admits the two prefactors alone and
  checks every initial array against the partner's. They train on the Mosaic `query_times_exp` and
  `query_times_softplus` kernels, on a B200 or H100, as the SoS prefactor runs did; 12 hours, about 4 h on a B200.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`; dogo stays excluded while no placeholder holds its faulty H100,
and the runs take nice 10, the other waiting runs' priority:

```sh
for run in rdb8deaab4c91 r7aa6c853dafd; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=standard,long --time=12:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G --nice=10 \
    --exclude=dogo,mastiff,collie,samoyed,doodle,terrier,akita --job-name="$run" --output="$d/training.log" \
    --error="$d/training.log" scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.query_prefactor_acceptance "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,H100
done
```

### Two and four times the learning rate at key width 64

Twelve runs at the reference shape and 1x budget (7,570 updates), requested on ORCD: the tanh query polynomial,
the exponential and `z h_t(z)` on 2026-11-23, and the exp and sigmoid prefactors on the same SoS core of `z`, and
`softplus(s) exp(s)`, on 2026-11-24. At `d_K` 4, doubling the schedule improved the exponential by 2.7% and
`z h_t(z)` with a degree-sixteen core by 2.9% ([results](results/pretraining/polynomial/dk_scaling/learning_rate/README.md)): is the
recipe's 1e-3 peak too low at `d_K` 64 as well? Six `d_K` 64 partners train again at two and four times their
schedule: the best score prefactor `f(s)` on each kernel family, `f(s) h_t(z)` with `z = softplus(s)` (softplus,
exp and sigmoid) and `softplus(s) exp(s)`, beside the query polynomial and the exponential. Kennel trains the
raw-score counterparts `f(s) h_t(s)` at the same rates, and the exponential and `z h_t(z)` at half
([learning rate at key width four](#learning-rate-at-key-width-four)).

| Run | Label | Kernel | Peak, floor rate | Partner (best) |
| --- | --- | --- | --- | --- |
| `r90776a5d4175` | `query-m8-dk64-w-decay-lr-double` | tanh query, m = 8, W decay | 2e-3, 2e-4 | `r25fffc16c2f3` (14.323) |
| `r9e36ee87aa7e` | `query-m8-dk64-w-decay-lr-quadruple` | tanh query, m = 8, W decay | 4e-3, 4e-4 | `r25fffc16c2f3` |
| `r19dfa87cb7ed` | `exp-head-scale-row-max-lr-double` | `exp(s)` | 2e-3, 2e-4 | `r6a76e7fbde45` (14.257) |
| `r530a1bce3597` | `exp-head-scale-row-max-lr-quadruple` | `exp(s)` | 4e-3, 4e-4 | `r6a76e7fbde45` |
| `r752878a0a030` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-lr-double` | `z h_t(z)`, core 8 | 2e-3, 2e-4 | `r841f35a24241` (14.095) |
| `r7924001c42f1` | `query-sos-core-m8-softplus-times-input-total-m9-rope-w-decay-lr-quadruple` | `z h_t(z)`, core 8 | 4e-3, 4e-4 | `r841f35a24241` |
| `r39d0469cc122` | `query-sos-m8-exp-prefactor-softplus-input-w-decay-lr-double` | `exp(s) h_t(z)`, core 8 | 2e-3, 2e-4 | `raeaa47865867` (14.067) |
| `r365f0c30f632` | `query-sos-m8-exp-prefactor-softplus-input-w-decay-lr-quadruple` | `exp(s) h_t(z)`, core 8 | 4e-3, 4e-4 | `raeaa47865867` |
| `rf0053d2b3b45` | `query-sos-m8-sigmoid-prefactor-softplus-input-w-decay-lr-double` | `sigmoid(s) h_t(z)`, core 8 | 2e-3, 2e-4 | `r5d578a29f080` (14.271) |
| `r101b6c157a6b` | `query-sos-m8-sigmoid-prefactor-softplus-input-w-decay-lr-quadruple` | `sigmoid(s) h_t(z)`, core 8 | 4e-3, 4e-4 | `r5d578a29f080` |
| `r2118e3531d89` | `exp-softplus-prefactor-lr-double` | `softplus(s) exp(s)` | 2e-3, 2e-4 | `rbd24b948a240` (14.132) |
| `re7d0d4e6a5b7` | `exp-softplus-prefactor-lr-quadruple` | `softplus(s) exp(s)` | 4e-3, 4e-4 | `rbd24b948a240` |

- **Recipe.** As at `d_K` 4: the partner's recipe with `optim.learning_rate` and `optim.min_learning_rate` multiplied
  by 2 or 4. Warmup, horizon, clipping, weight decay, betas, seed 42, data order and every model setting are the
  partner's; per-group multipliers such as `optim.query_coefficient_learning_rate_scale` are relative, so every
  parameter's rate scales. Every run takes what `scaffolds.records create` gives a fresh copy of its partner, which
  predates both: head RMSNorm's max-abs prescale and, for the plain exponential, its row-maximum shift, the same
  functions. `softplus(s) exp(s)` keeps the unshifted exponential: the fused kernel shifts the plain one alone. The
  recipes read ORCD's copies of the dataset manifests (`/home/rafah/projects/ofm/datasets/fineweb_12b`), which hash
  as the partners'. A numerical failure is a result: its record, metrics and log are kept.
- **Acceptance.** The [adapter](learning_rate_acceptance.py) pins these six partners and admits each at 2 and 4. The
  query, exponential and `softplus(s) exp(s)` runs qualify through the shared runtime checks and the SoS runs through
  `softplus_sos_acceptance`, each on the recipe at its partner's rate and manifest paths. All train on ORCD's H100s,
  where the Mosaic softplus-SoS and prefactor kernels are qualified (H100 and B200 only). Before its runs launch,
  each kernel qualifies on an ORCD H100 80GB HBM3 (driver 595.112.07) at its runs' launch commit through
  `validation/qualify_acceptance_orcd.sbatch`, which runs the ×4 run's full acceptance without training: every test
  stage, initialization, a 20-update pilot and resume
  ([validation](../../scaffolds/transformer/validation/README.md#orcd-h100-acceptance-qualification-2026-11-23)).
- **Time.** `orcd.sbatch` requeues each run before its time limit and after preemption; acceptance's pilot projects
  each run against ORCD's 48-hour horizon.

| Kernel | Launch commit | Qualification job, node | Backend | Tests passed: CPU, distributed, GPU | Pilot, s/update | Projected run |
| --- | --- | --- | --- | --- | ---: | ---: |
| tanh query, m = 8 | `db4b0a35` | 30276124, node4109 | Mosaic | 584, 10, 76 | 2.18 | 4.85 h |
| `exp(s)` | `db4b0a35` | 30276129, node2501 | fused | 478, 10, 88 | 2.11 | 4.66 h |
| `z h_t(z)`, core 8 | `a189117e` | 30341125, node2501 | Mosaic | 941, 11, 170 | 2.54 | 5.53 h |
| `exp(s) h_t(z)`, core 8 | `a189117e` | 30341126, node2501 | Mosaic | 1,249, 11, 258 | 2.58 | 5.64 h |
| `sigmoid(s) h_t(z)`, core 8 | `a189117e` | 30341127, node2501 | Mosaic | 1,249, 11, 258 | 2.70 | 5.88 h |
| `softplus(s) exp(s)` | `a189117e` | 30341128, node2501 | fused | 511, 11, 124 | 3.16 | 6.87 h |

The SoS and `softplus(s) exp(s)` runs capture gradient events, so their CPU stage includes
`tests/test_gradient_events.py`. ORCD's launcher keeps temporary files node-local, as Kennel's does: inside the
worktree, that test's scratch study is recorded with paths relative to the checkout, which the records cannot
resolve again ([validation](../../scaffolds/transformer/validation/README.md#orcd-h100-acceptance-qualification-2026-11-23)).

Submit from the study's worktree root after committing the frozen execution set, once each kernel's qualification
has passed. Each run launches at the commit its kernel qualified at: acceptance's cached test stages key on the
source commit, so production reuses the qualification's test reports. The query and exponential runs launched at
`db4b0a35`; the SoS and `softplus(s) exp(s)` runs launch at `a189117e`, which keeps the launcher's temporary
files node-local.

```sh
submit() {  # run, launch commit
  sbatch --parsable --job-name="$1" --output="experiments/transformer_pp/runs/$1/training.log" \
    --gres=gpu:h100:1 --exclude=node3009,node3209,node2900,node1708,node1709,node4508,node2801,node3409 \
    scaffolds/transformer/launchers/orcd.sbatch experiments.transformer_pp.learning_rate_acceptance \
    "experiments/transformer_pp/runs/$1/config.yaml" "$2" 1 H100
}
for run in r90776a5d4175 r9e36ee87aa7e r19dfa87cb7ed r530a1bce3597; do
  submit "$run" db4b0a3538e2da7d2d3fc433b5851a96675ada32
done
for run in r752878a0a030 r7924001c42f1 r39d0469cc122 r365f0c30f632 rf0053d2b3b45 r101b6c157a6b r2118e3531d89 \
    re7d0d4e6a5b7; do
  submit "$run" a189117e2773fb5053ad1b687c58ec00b522da71
done
```

### Exponential prefactors at key width four

Two runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-25 on Kennel: `f(s) e^s`, f = softplus
or sigmoid of the raw score, at `d_K` 4. At `d_K` 64 they gained 0.88% and 0.50% over the exponential
(`rbd24b948a240`, 14.132; `rd7c9f610e9dc`, 14.186; exp `r6a76e7fbde45`, 14.257): do they at `d_K` 4, against the
exponential's 19.190 at the same rate?

| Run | Label | Kernel | Partner |
| --- | --- | --- | --- |
| `r8aead78ffa55` | `exp-head-scale-row-max-softplus-prefactor-dk4` | `softplus(s) e^s` | `r2739c80cc032` |
| `r7530874e8610` | `exp-head-scale-row-max-sigmoid-prefactor-dk4` | `sigmoid(s) e^s` | `r2739c80cc032` |

- **Recipe.** The shifted exponential's recipe at `d_K` 4 (`r2739c80cc032`) with `model.attention_score_prefactor`,
  head RMSNorm's max-abs prescale and the blocked backend's causal strips, the one implementation that applies the
  row-maximum shift to a score function: the fused kernel shifts the plain exponential alone, and at `d_K` 4 the scores
  pass `e^s`'s FP32 range. The prefactor adds no parameter, so each run starts from the partner's parameters.
- **Acceptance.** The [adapter](narrow_exp_prefactor_acceptance.py) pins the partner, admits the two prefactors alone
  and checks every initial array against the partner's. The strips are plain JAX, on a B200, B300 or H100; 23 hours.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`; dogo stays excluded while no placeholder holds its faulty H100,
and the runs take nice 10, the other waiting runs' priority:

```sh
for run in r8aead78ffa55 r7530874e8610; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=standard,long --time=23:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G --nice=10 \
    --exclude=dogo,mastiff,collie,samoyed,doodle,terrier --job-name="$run" --output="$d/training.log" \
    --error="$d/training.log" scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.narrow_exp_prefactor_acceptance "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300,H100
done
```

### Twice the Chinchilla budget at key width four

Four runs at the reference shape and 2x Chinchilla (15,140 updates), requested 2026-11-24 on Kennel. At `d_K` 4 and
1x, each kernel's best learning rate leaves `z h_t(z)` with a degree-sixteen SoS core 2.5% ahead of the exponential
(18.203 at four times the schedule's rate against 18.667 at twice it): does more data widen or narrow that lead? A
longer schedule usually prefers a lower rate, so each kernel also trains at half its best rate.
[Results](results/pretraining/polynomial/dk_scaling/dk4/narrow_key_budget/README.md).

| Run | Label | Kernel | Peak, floor rate | Partner |
| --- | --- | --- | --- | --- |
| `r41562d2eac42` | `exp-head-scale-row-max-dk4-lr-double-2x` | `exp(s)` | 2e-3, 2e-4 | `rcc51ed9dbca8` |
| `r0303c5fcd9b6` | `exp-head-scale-row-max-dk4-2x` | `exp(s)` | 1e-3, 1e-4 | `rcc51ed9dbca8` |
| `rc81683587538` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-quadruple-2x` | `z h_t(z)`, core 16 | 4e-3, 4e-4 | `rdc43b5c9d2d0` |
| `r0ee4e14367df` | `query-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-double-2x` | `z h_t(z)`, core 16 | 2e-3, 2e-4 | `rdc43b5c9d2d0` |

- **Recipe.** Each run is its partner's recipe (the learning-rate sweep's best at 1x) with `derive_recipe.py
  --budget 2`'s schedule (15,140 updates, warmup 910, validation every 200 updates through 3,000 and every 1,000
  after), at the partner's peak and floor rates or half of them. Batch, seed 42, data order and every model setting
  are the partner's, so a run starts from its partner's parameters.
- **Acceptance.** The [adapter](narrow_key_budget_acceptance.py) pins both partners and admits their recipes at the
  2x schedule and those two rates alone. Each run qualifies through the [learning-rate
  adapter](learning_rate_acceptance.py) on the recipe at its partner's budget and rate: the exponential on its fused
  kernel on a B300 or H100, `z h_t(z)` on the fused row-power kernel on a B200 or B300. The Mosaic row-power kernels
  are a third faster on a B200 but take the output cotangent in BF16, which loses the gradient in rows one key
  dominates, rows these runs reach (scores to 250 in seven of fifteen layers at 1x); the 1x partners trained on the
  fused kernel.
- **Time limits.** The partners trained in 3.1 h (B300) and 8.3 h (3.96 s per update on a B200), so these take about
  6.5 and 17 hours: 10 and 24 hours leave acceptance's two-hour reserve.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`. They were submitted held, and released once the degree-eight
core's learning-rate runs ([learning rate](#learning-rate-at-key-width-four)) started:

```sh
submit() {  # partition, time limit, GPU types, excluded nodes, run
  d="experiments/transformer_pp/runs/$5"
  sbatch --parsable --partition="$1" --time="$2" --gres=gpu:1 --cpus-per-task=16 --mem=128G --exclude="$4" --hold \
    --job-name="$5" --output="$d/training.log" --error="$d/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.narrow_key_budget_acceptance \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 "$3"
}
b300=shiba,dogo,mastiff,collie,samoyed,doodle,terrier  # the fused exponential: B300 (akita)
blackwell=dogo,mastiff,collie,samoyed,doodle,terrier   # the fused row-power kernel: B200 or B300
submit standard,long 10:00:00 B300,H100 "$b300" r41562d2eac42
submit standard,long 10:00:00 B300,H100 "$b300" r0303c5fcd9b6
submit standard,long 24:00:00 B200,B300 "$blackwell" rc81683587538
submit standard,long 24:00:00 B200,B300 "$blackwell" r0ee4e14367df
```

### A degree-twelve SoS core under exp of the raw score at key width 64

Two runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-25 on Kennel: `e^s h_t(z)`,
`z = softplus(s)`, with a degree-twelve query SoS core at `d_K` 64, at one and two times the schedule's learning
rate. Its degree-eight core is the best RoPE polynomial at this shape (`raeaa47865867`, 14.067; 14.001 at twice the
rate, on ORCD). With the factor `z` in exp's place, the degree-twelve core tied the degree-eight one (`rf637de9b65b1`
14.093, `r841f35a24241` 14.095): does exp of the raw score gain from the higher degree?
[Results](results/pretraining/parametrizations/prefactors/exp_prefactor_core_degree/README.md).

| Run | Label | Peak, floor rate | Partner |
| --- | --- | --- | --- |
| `r99fe75016666` | `query-sos-m12-exp-prefactor-softplus-input-w-decay` | 1e-3, 1e-4 | `rf637de9b65b1` |
| `rafbba8d1794f` | `query-sos-m12-exp-prefactor-softplus-input-w-decay-lr-double` | 2e-3, 2e-4 | `rf637de9b65b1` |

- **Recipe.** The degree-twelve `z h_t(z)` recipe (`rf637de9b65b1`) with exp of the raw score in place of the factor
  `z` (`model.attention_score_prefactor: exp`, `attention_coefficient_input_power: 0`, total degree twelve), head
  RMSNorm's max-abs prescale, and its peak and floor rates multiplied by 1 or 2. The factor adds no parameter, so each
  run starts from the partner's parameters.
- **Kernels.** The Mosaic `query_softplus_times_exp` kernels, qualified to degree twelve at `d_K` 64 for this family
  alone (`mosaic.api.PREFACTOR_DEGREE_LIMITS`; the GPU suite's degree-twelve cases run in each run's acceptance on
  its GPU); every other prefactor family stops at degree eight. At this width the scores stay below 15, where
  `z^12 e^s` is far inside FP32.
- **Acceptance.** The [adapter](wide_exp_prefactor_sos_acceptance.py) pins the partner, admits the two rates alone and
  checks every initial array against the partner's; on a B200 or H100. The partner took 6.3 h on a B200: 12 hours.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`; dogo stays excluded while no placeholder holds its faulty H100,
and the runs take nice 10, the other waiting runs' priority:

```sh
for run in r99fe75016666 rafbba8d1794f; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=standard,long --time=12:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G --nice=10 \
    --exclude=dogo,mastiff,collie,samoyed,doodle,terrier,akita --job-name="$run" --output="$d/training.log" \
    --error="$d/training.log" scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.wide_exp_prefactor_sos_acceptance "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,H100
done
```

### The softplus prefactor on the raw score at key width four

Three runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-25 on Kennel: `softplus(s) h_t(s)`,
the degree-eight query SoS core on the raw score under the softplus prefactor, at `d_K` 4 and one, two and four times
the schedule's learning rate. At `d_K` 64 the prefactor helped as much on the raw score (`r41662adb22fa`, 14.097) as on
`z = softplus(s)` (`r841f35a24241` `z h_t(z)`, 14.095), and on its own the input made no difference at `d_K` 4 (`h_t(s)`
19.762, `h_t(z)` 19.753). At `d_K` 4 only `z h_t(z)` has run with a prefactor (`rabfbab32a594`, 19.463; four times
18.569): does the raw score serve as well there?
[Results](results/pretraining/polynomial/dk_scaling/dk4/narrow_softplus_prefactor_sos/README.md).

| Run | Label | Peak, floor rate | Partner |
| --- | --- | --- | --- |
| `r382ea631f6f4` | `query-sos-m8-softplus-prefactor-raw-input-w-decay-dk4` | 1e-3, 1e-4 | `reea3d6436271` |
| `r0df2e1783a49` | `query-sos-m8-softplus-prefactor-raw-input-w-decay-dk4-lr-double` | 2e-3, 2e-4 | `reea3d6436271` |
| `rbb13b7964401` | `query-sos-m8-softplus-prefactor-raw-input-w-decay-dk4-lr-quadruple` | 4e-3, 4e-4 | `reea3d6436271` |

- **Recipe.** The raw-score SoS core's recipe at `d_K` 4 (`reea3d6436271`, `h_t(s)`, 19.762) with
  `model.attention_score_prefactor: softplus` and its peak and floor rates multiplied by 1, 2 or 4; its max-abs head
  RMSNorm and gradient-event capture stay. The prefactor adds no parameter, so each run starts from the partner's
  parameters.
- **Acceptance.** The [adapter](narrow_prefactor_sos_acceptance.py) pins the partner, admits the three rates alone and
  checks every initial array against the partner's. The runs train on the Mosaic `query_times_softplus` kernels, on a
  B200 or H100 (`d_K` 4 qualified 2026-11-20); `z h_t(z)` with the degree-eight core took 4.7 h on a B200: 9 hours.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`; dogo stays excluded while no placeholder holds its faulty H100,
and the runs take nice 10, the other waiting runs' priority:

```sh
for run in r382ea631f6f4 r0df2e1783a49 rbb13b7964401; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=standard,long --time=9:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G --nice=10 \
    --exclude=dogo,mastiff,collie,samoyed,doodle,terrier,akita --job-name="$run" --output="$d/training.log" \
    --error="$d/training.log" scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.narrow_prefactor_sos_acceptance "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,H100
done
```

### Pure tanh square factors for z h_t(z) at key width four

Two runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-23 on Kennel: `z h_t(z)`,
`z = softplus(s)`, `h_t = A_t^2 + B_t^2` of core degree sixteen at `d_K` 4 (`r2e7f5617fdf2`, which ties the
exponential), with its factor generator alone changed. Each factor is a pure tanh fraction of its fixed Taylor
factor,

`F_j(x_t) = f_j tanh(w_j^T x_hat_t + beta_j)`,

in place of `f_j (1 + b_j + a_j tanh(W_j^T x_t)) / 2`. `x_hat_t` is the raw attention-block input at unit L2 norm,
`w_j` start at zero and every `beta_j` at atanh(1/2), as in the
[pure tanh direct runs](#pure-tanh-coefficients-with-softplus-and-exp-prefactors-at-key-width-four): every factor
starts at half its Taylor factor and tanh' at 3/4, so each query's `z h_t(z)` starts at a quarter of `z T_16(z)`,
a scale head RMSNorm removes wherever a head's output is well above its epsilon. Weight decay 0.1 applies to `w_j`
and none to `beta_j`; seed 42, data order, schedule and every other setting are the partner's. The second run
also doubles the learning-rate schedule (`optim.learning_rate` 0.002, `optim.min_learning_rate` 0.0002; warmup and
horizon kept), as the doubled-learning-rate runs at `d_K` 4 do for the exponential (`rcc51ed9dbca8`) and the affine
factors (`rd5cc0aec9712`). Results: [the first run](results/pretraining/polynomial/dk_scaling/dk4/pure_tanh_prefactors/README.md),
[the second](results/pretraining/polynomial/dk_scaling/dk4/pure_tanh_sos_rates/README.md).

| Run | Label | Weight | Core degree | Learning rate |
| --- | --- | --- | ---: | ---: |
| `r70e98e1944d5` | `query-pure-tanh-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4` | `z h_t(z)`, pure tanh factors | 16 | 0.001 |
| `r772cbbc3a0d9` | `query-pure-tanh-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-double` | `z h_t(z)`, pure tanh factors | 16 | 0.002 |

- **Kernel.** The row-power shifted fused kernel
  ([validation](../../scaffolds/transformer/validation/README.md#row-power-shifted-query-polynomials-2026-11-21)),
  which evaluates any per-query coefficients; the generator expands the factors in FP32 as the affine one does. The
  Mosaic kernels take no pure tanh inner bias.
- **Acceptance.** The [adapter](pure_tanh_sos_acceptance.py) pins the partner and admits its recipe with the seven
  generator settings alone, or with them and the doubled schedule, on the fused backend on a B200 or B300. The kernel's GPU cases with this generator
  passed on a B200 (job 11890).
- **Time limit.** The partner trained in 7.8 h (3.6 s per update on a B200); 12 hours leave acceptance's two-hour
  reserve.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`; dogo stays excluded while no placeholder holds its faulty H100:

```sh
run=r70e98e1944d5  # and r772cbbc3a0d9
d="experiments/transformer_pp/runs/$run"
sbatch --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=12:00:00 \
  --exclude=collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$run" \
  --output="$d/training.log" --error="$d/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.pure_tanh_sos_acceptance \
  "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300
```

### Prefactors and the plain coefficient input for the pure tanh SoS core at key width four

Four runs at the reference shape and 1x budget (7,570 updates), requested 2026-11-26 on Kennel: the pure tanh
square-factor SoS core of degree sixteen at `d_K` 4 ([above](#pure-tanh-square-factors-for-z-h_tz-at-key-width-four),
`r70e98e1944d5`, 19.385 at the recipe's rate) at four times the rate, where the affine core does best
(`rdc43b5c9d2d0`, 18.203), under the softplus input prefactor (`z h_t(z)`) or exp of the raw score (`e^s h_t(z)`,
codex's affine `r8609e3605f85`), each with its partner's raw-input L2 coefficient normalization or with the affine
runs' plain input, the gain-applied pre-attention RMSNorm activation.
[Results](results/pretraining/polynomial/dk_scaling/dk4/pure_tanh_sos_rates/README.md).

| Run | Label | Weight | Coefficient input |
| --- | --- | --- | --- |
| `rab2bd658a26f` | `query-pure-tanh-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-lr-quadruple` | `z h_t(z)` | raw, unit L2 |
| `r7d5720ce44c8` | `query-pure-tanh-sos-core-m16-exp-prefactor-softplus-input-rope-w-decay-dk4-lr-quadruple` | `e^s h_t(z)` | raw, unit L2 |
| `re92a9fc818e5` | `query-pure-tanh-sos-core-m16-softplus-times-input-total-m17-rope-w-decay-dk4-plain-input-lr-quadruple` | `z h_t(z)` | post-RMSNorm |
| `rdd3a1dfc453f` | `query-pure-tanh-sos-core-m16-exp-prefactor-softplus-input-rope-w-decay-dk4-plain-input-lr-quadruple` | `e^s h_t(z)` | post-RMSNorm |

- **Recipe.** `r70e98e1944d5` with its peak and floor rates multiplied by 4 (4e-3, 4e-4) and, for `e^s h_t(z)`,
  `model.attention_score_prefactor: exp` with input power 0 (total degree sixteen); for the plain input,
  `attention_coefficient_input_source: post_rmsnorm` and `attention_coefficient_input_normalization: none`.
  Neither change alters a parameter, so every run starts from the partner's parameters.
- **Kernels.** The row-power shifted fused kernel on a B200 or B300. Its shift of exp of the raw score comes from
  codex's branch `codex/dk4-exp-softplus-sos-lr` (`b75211cb`), merged into this one, which therefore merges after
  it. Raw-input L2 under a score prefactor is admitted here: the generator normalizes its input before projection
  for any score function (`configs/base.py`, `attention/multihead.py`, test in `test_softplus_sos_raw_input.py`).
- **Acceptance.** The [adapter](pure_tanh_sos_prefactor_acceptance.py) pins the partner, admits the four variants
  alone and checks every initial array against the partner's.
- **Time limit.** `z h_t(z)` trains at 3.9 s per update on a B300 (8.2 h) and codex's `e^s h_t(z)` at 5.9 s
  (12.4 h); 20 hours leave acceptance's two-hour reserve.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`. While shiba and dogo load a 620.70.06 kernel module under
620.70.10 libraries (NVML version mismatch from 2026-11-26), akita is the only node that starts these runs:

```sh
for run in rab2bd658a26f r7d5720ce44c8 re92a9fc818e5 rdd3a1dfc453f; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=standard,long --time=20:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G --nice=10 \
    --exclude=collie,dogo,doodle,mastiff,samoyed,shiba,terrier --job-name="$run" --output="$d/training.log" \
    --error="$d/training.log" scaffolds/transformer/launchers/kennel.sbatch \
    experiments.transformer_pp.pure_tanh_sos_prefactor_acceptance "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300
done
```

## Max-abs ALiBi exp and 12-layer width-640 4x runs

Four runs, requested 2026-11-21 on Kennel, with the settings `scaffolds.records create` gives a fresh recipe: head
RMSNorm's max-abs prescale (`model.attention_head_rms_prescale: max_abs`) and, for the exponential, its row-maximum
shift (`model.attention_exp_shift: row_max`). Each is a recipe of an earlier section with these settings alone:
seed (42), data order, schedule and initialization are that recipe's, and the settings add no parameter. Evaluated
plainly, these recipes train with attention row sums above 2e14, where the plain head RMSNorm arithmetic's FP32
gradient is inexact
([measurement](../../scaffolds/transformer/validation/README.md#head-rmsnorm-backward-at-run-checkpoints-2026-11-20));
the stable evaluations compute the same functions exactly. Plain, the recipes ended within 0.16% of these runs'
perplexities.

| Run | Label | Kernel | Recipe | Change | Adapter |
| --- | --- | --- | --- | --- | --- |
| `rcb0ee48a6e75` | `exp-alibi-fixed-no-rope-row-max-max-abs-head-rms` | exp with ALiBi's fixed slopes, no RoPE | [ALiBi exp](#alibi-on-softmax-and-exp) | row shift and prescale | generic |
| `r775f6499974f` | `query-m12-sum-of-squares-w-decay-l12-d640-4x-max-abs-head-rms` | query SoS, `m = 12` | [4x query SoS](#the-12-layer-width-640-shape-at-four-times-its-1x-budget) | prescale | coefficient forms |
| `rf1fad040d27d` | `fixed-m12-l12-d640-4x-max-abs-head-rms` | fixed Taylor, `m = 12` | [4x fixed Taylor](#the-12-layer-width-640-shape-at-four-times-its-1x-budget) | prescale | generic |
| `r3474c2559dd7` | `query-m12-sos-softplus-prefactor-w-decay-l12-d640-4x-max-abs-head-rms` | `z h_t(z)`, core degree twelve | [4x `z h_t(z)`](#the-12-layer-width-640-shape-at-1x-2x-and-4x) | prescale | softplus SoS |

- **Results.** The ALiBi exp run in the [alibi_decay topic](results/pretraining/fox_alibi/alibi_decay/README.md), the
  4x query SoS and fixed Taylor runs in the
  [budgets collection](results/pretraining/scalings/l12_d640/budgets/README.md#four-times-the-budget), and the 4x
  `z h_t(z)` run, with query SoS as a comparison, in
  [softplus SoS at this shape](results/pretraining/scalings/l12_d640/softplus_sos/README.md). The other 4x runs at
  this shape stay below 2e14 (static, softplus input, SoS without the prefactor, exp) or pass it only at the last
  two validations (query: 6.1e14 at 30,000, 6.2e14 at 30,205), so they keep the plain evaluation.
- **Kernels and GPUs.** The ALiBi exp run on the blocked backend's causal strips, which evaluate the shift over the
  decayed logits; query SoS and fixed Taylor on the Mosaic polynomial kernels; `z h_t(z)` on the Mosaic transformed
  kernels. The prescale is head RMSNorm's own arithmetic after any kernel, qualified on B200, B300 and H100
  ([validation](../../scaffolds/transformer/validation/README.md#head-rmsnorm-max-abs-prescale-2026-11-20)). The
  ALiBi exp, query SoS and fixed Taylor runs trained on `akita`'s B300, `z h_t(z)` on `shiba`'s B200; each record
  lists its attempts.
- **Acceptance.** The [coefficient-forms](coefficient_forms_acceptance.py) and [softplus SoS](softplus_sos_acceptance.py)
  adapters pin their controls' recipes and compare without the prescale; the softplus SoS adapter's 4x control is
  the query SoS run here. The generic acceptance pins none. `tests/test_max_abs_runs.py` checks each run's settings
  and adapter and the ALiBi exp recipe against its forget-gate source; the 4x recipes' derivations are checked with
  their comparisons. Every allocation also runs the selected CPU and GPU suites, the full-recipe pilot and a
  fresh-process resume.
- **Time limits.** 1.4 times the recipe's slowest recorded rate under the plain evaluation on the slowest GPU type
  listed (H100 SXM), plus acceptance's two-hour reserve, rounded up to whole hours:

  | Run | Plain evaluation's wall clock, hours | Limit, h |
  | --- | --- | ---: |
  | `rcb0ee48a6e75` | 10.3-10.5 on H100 SXM (4.9-5.0 s per update) | 17 |
  | `r775f6499974f` | 5.1 on B300 to 7.1 on H100 SXM | 12 |
  | `rf1fad040d27d` | 4.5 on B300 to 6.0 on H100 SXM | 11 |
  | `r3474c2559dd7` | 8.7-9.0 on H100 SXM | 15 |

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES` (never preempt lucastor); `long` jobs preempt `sweep` jobs on
the eligible nodes. The ALiBi exp run takes `--nice=1000`, which orders it behind the polynomial runs only while
they are pending for the same GPUs:

```bash
submit() {  # partition, time limit, adapter, GPU types, excluded nodes, run, nice
  sbatch --parsable --partition="${1:?standard or long}" --time="$2" --nice="${7:?nice}" --gres=gpu:1 \
    --cpus-per-task=16 --mem=128G --exclude="$5" --job-name="$6" \
    --output="experiments/transformer_pp/runs/$6/training.log" --error="experiments/transformer_pp/runs/$6/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$3" \
    "experiments/transformer_pp/runs/$6/config.yaml" "$(git rev-parse HEAD)" 1 "$4"
}
# dogo's H100 at Slurm index 4 fails CUDA initialization (CLUSTERS.md): drop dogo from a list only while a standard
# placeholder job of ours holds that GPU and will outlast every start and requeue of the run.
b300=shiba,dogo,mastiff,collie,samoyed,doodle,terrier  # B300 (akita)
b200=akita,dogo,mastiff,collie,samoyed,doodle,terrier  # B200 (shiba)
submit long 12:00:00 coefficient_forms_acceptance B300,H100 "$b300" r775f6499974f 0  # query SoS
submit standard 15:00:00 softplus_sos_acceptance H100,B200 "$b200" r3474c2559dd7 500  # z h_t(z), job 10347
submit long 11:00:00 acceptance B300,H100 "$b300" rf1fad040d27d 0                    # fixed Taylor
submit long 17:00:00 acceptance B300,H100 "$b300" rcb0ee48a6e75 1000                 # ALiBi exp
```

## Degree-eight polynomial gradient dynamics

The [diagnostic topic](staging/polynomial_gradient_dynamics/README.md) collects the training measurements, including those from the sum-of-squares run.

Two independent Kennel reruns compare the learned static and query-conditioned polynomials on the same
packed batches. Each repeats its own source recipe, including seed 42, 7,570 updates, factorial scaling,
Mosaic attention and the original per-head RMSNorm arithmetic.

| Coefficients | Source | Instrumented run |
| --- | --- | --- |
| Query, diagonal tanh | `r25fffc16c2f3` | `r1422e8000207` |
| Learned static | `r9c69dd7cfc8d` | `r6f55fe172f41` |

Every update records each stored coefficient's signed pre-clip gradient and actual AdamW displacement,
the global gradient norm and clip multiplier. The query run also records each projection vector's gradient
and displacement norms. The per-coordinate arrays in `query_dynamics_updates_<last-step>.npz` have axes
update, layer, head, degree. Full parameter snapshots use `query_dynamics_parameters_<step>.npz` at step
1 and each evaluation.

At updates 1, 100, 455, 1,500, 4,000, 6,376 and 7,500, and at newly retained post-warmup gradient events,
a separate backward pass replays the complete batch on the pre-update parameters. The replay uses the
training kernel and differentiates through the actual head RMSNorm, including epsilon and gain.
The archive `query_dynamics_queries_<step>.npz` records signed and absolute contribution sums, largest
and top-eight absolute contributions and the batch hash. Gradients use stored-parameter units, including
the inverse factorial, and the batch-mean loss. Query runs also measure the tanh gate mean, saturation
fraction, summed projection-gradient norms and norm of the summed projection gradient. Each replay
compares its sums with both parameter autodiff and the pre-clip training gradient. Retained events and
update 6,376 also replay the next batch at identical parameters.

For each order in layers 0, 1, 7 and 14, the archive keeps the largest absolute single-query contribution
across the batch and heads, and a query from a different sequence at the same position and head. Selection
is separate for bias and amplitude. Each selected row includes the native head output before normalization,
its incoming and outgoing loss gradients, normalization gain, the order's factorial-scaled value moment,
the sum of absolute weighted value norms, and each causal key's score, weight and gradient contribution. Query rows also retain the tanh gate, its amplitude,
the incoming activation vector and its multiplier in the projection gradient.
The key decomposition recomputes score/value products in FP32. Both the reconstructed output and native
output are retained. The query model additionally measures each native coefficient readout's cotangent.
A checkpoint replay on four full-length sequences from the original step-7,500 model qualifies each
decomposition against native parameter autodiff. Numerical errors are saved alongside every sampled batch.

Submit from this worktree at the frozen launch commit. Both jobs use one GPU, and the slightly lower
static priority lets the query run claim the first available GPU when they compete for the same slot.

```bash
for id in r1422e8000207 r6f55fe172f41; do
  nice=0
  if [ "$id" = r6f55fe172f41 ]; then nice=1; fi
  run=experiments/transformer_pp/runs/$id
  sbatch --parsable --partition=long --nice="$nice" --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --time=36:00:00 --exclude=mastiff,collie,samoyed,doodle,terrier \
    --export=ALL,LD_LIBRARY_PATH=/data/cl/u/rafah/home/.cache/nvidia-driver-libs/620.70.06 \
    --job-name="$id" --output="$run/training.log" --error="$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.query_dynamics_acceptance \
    "$run/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100,B200
done
```

## Negative attention weights in the static coefficient fork

Evaluation `r2b0b5f27937c` measures how much negative polynomial weights contribute to each head's value sum on the shared step-500 checkpoint and both step-2,000 checkpoints. The [gradient-dynamics topic](staging/polynomial_gradient_dynamics/README.md) reports the result. The recipe pins the parent states, the original validation manifest, the first diagnostic row and 31 more rows spaced 152 sequences apart across the 4,864-row validation set. Each parent sees the same complete 2,048-token contexts. At each layer, the study compares the signed head output with the output after zeroing negative weights on that layer's native inputs, applying the same learned head RMSNorm to each. The network's own forward pass supplies the next layer's inputs. All checkpoints are read-only.

From the evaluation worktree on Kennel, with `parent_runs` pointing to the directory containing the retained fork runs, launch with:

```bash
run=r2b0b5f27937c
study=experiments/transformer_pp
sbatch --parsable -p standard -w dogo --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G --time=01:00:00 \
  --export=ALL,LD_LIBRARY_PATH=/data/cl/u/rafah/home/.cache/nvidia-driver-libs/620.70.06 \
  --job-name="$run" --output="$PWD/$study/runs/$run/training.log" --error="$PWD/$study/runs/$run/training.log" \
  "$study/evaluate_signed_values.sbatch" "$PWD" "$(git rev-parse HEAD)" "$run" "$parent_runs"
```

### Replay of the largest learned-static spikes

On Kennel, replay the full 256-sequence training batches for updates 1,676 and 4,279 of `r6f55fe172f41` with the original H100 attention backend. Each evaluation starts at the checkpoint immediately before the update and records which query contributes the largest absolute gradient to the selected coefficient. The recipe selects the layer, head and degree identified by the original training probe. [Gradient dynamics results](staging/polynomial_gradient_dynamics/README.md)

The replay module and its Slurm launcher are preserved with the exact probe used on the H100. To reproduce, first create a worktree with `git worktree add --detach worktrees/reproduce-static-spike-rows a538ed5547bb5db206a91c795b2335bdbdd7a15d`, enter it, and sync the locked CUDA environment as described in `CLUSTERS.md`. The original launch command from that worktree was

```bash
study=experiments/transformer_pp
run="$study/runs/r5598c4889939"
parent=/data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r6f55fe172f41
sbatch --parsable --partition=standard --nodelist=dogo --gres=gpu:h100:1 --cpus-per-task=8 --mem=72G \
  --time=00:40:00 --job-name=r5598c4889939 --output="$run/training.log" --error="$run/training.log" \
  --export=ALL,LD_LIBRARY_PATH= "$study/evaluate_static_spike_rows.sbatch" "$PWD" \
  a538ed5547bb5db206a91c795b2335bdbdd7a15d "$run" "$parent"
```

### Same-input weight signs across query update 5,117

[Evaluation r7223ac463a5d](runs/r7223ac463a5d/) replays one AdamW update in memory from the gradient-event checkpoint of [r1422e8000207](runs/r1422e8000207/). The first-position weight comes from the native head output projected onto its value vector. The two endpoint forward passes use the same 256 training sequences. The run retains the unscaled head and value vectors, normalized outputs, weight signs, pre-normalization RMS and normalized output cosines. Its compact metrics and [gradient-dynamics report](staging/polynomial_gradient_dynamics/README.md) identify the spike-driving row and count crossings with saturated endpoints.

To reproduce on Kennel, run the following in the locked CUDA environment on one H100 from the diagnostic's execution commit `b19fb178`, with the historical checkpoint and packed data available. The two arguments identify the archived parent and an existing directory for the replay's summary and row arrays.

```bash
JAX_PLATFORMS=cuda python -m experiments.transformer_pp.evaluate_query_sign_crossing \
  /data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r1422e8000207 \
  "$replay_output_directory"
```

### Same-input weight signs across static optimizer updates

[Evaluation r88635b8e2ddb](runs/r88635b8e2ddb/) measures first-token weight signs before and after three recorded gradient spikes and one ordinary update of [the learned-static model](runs/r6f55fe172f41/). To reproduce on Kennel, use the evaluation's frozen source commit, its locked CUDA environment, and one H100. Run the following from that checkout with the archived parent checkpoints and packed data available.

```bash
JAX_PLATFORMS=cuda python -m experiments.transformer_pp.evaluate_static_sign_crossings \
  experiments/transformer_pp/runs/r88635b8e2ddb \
  /data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r6f55fe172f41
```

[Evaluation r64700e9b9c8e](runs/r64700e9b9c8e/) repeats the two spike-driving coordinates using the four-sequence microbatch of the original [gradient attribution](runs/r5598c4889939/). From this evaluation's frozen source commit, run

```bash
JAX_PLATFORMS=cuda python -m experiments.transformer_pp.evaluate_static_first_token_targets \
  experiments/transformer_pp/runs/r64700e9b9c8e \
  /data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r6f55fe172f41
```

### Predictions across ordinary static update 7,501

[Evaluation r78d3f78617e0](runs/r78d3f78617e0/) measures the next-token distribution for each of the 256 first tokens in the original training batch, before and after replaying the step from checkpoint 7,500. The same forward pass records the head weights, which are checked against the [static sign replay](runs/r88635b8e2ddb/). To reproduce on Kennel, run this command on one H100 from the evaluation’s frozen source with its locked CUDA environment and the parent artifacts available.

```bash
JAX_PLATFORMS=cuda python -m experiments.transformer_pp.evaluate_static_first_token_predictions \
  experiments/transformer_pp/runs/r78d3f78617e0 \
  /data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r6f55fe172f41
```

### Attention-output rotations at every position on static update 7,501

This replay measures the angle between each head's outputs on the same token before and after the optimizer step, both before and after head RMSNorm. It covers all 2,048 positions and preserves counts by exact position and quantiles across position ranges. [Evaluation rfab03cf9c439](runs/rfab03cf9c439/) · [Gradient-dynamics results](staging/polynomial_gradient_dynamics/README.md#attention-output-rotations-throughout-the-context)

To reproduce on Kennel, use one H100, the evaluation's frozen source and locked CUDA environment, the original training checkpoint and packed data, and the retained first-token arrays from the static sign replay.

```bash
JAX_PLATFORMS=cuda python -m experiments.transformer_pp.evaluate_static_position_rotations \
  experiments/transformer_pp/runs/rfab03cf9c439 \
  /data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/r6f55fe172f41
```

## First-token sign changes across an ordinary optimizer update

Evaluation [r19b266ac9624](runs/r19b266ac9624/) pairs the archived first-token head outputs immediately before update 7,500 of direct-query run `r119a33436bf9` with a forward pass on the same 256 packed sequences at checkpoint 7,500. A second pass holds the model fixed at checkpoint 6,375 and checks agreement with the archived pre-update 6,376 probe. Both passes used Kennel job 22513 on one NVIDIA B200, the native Mosaic implementation, and four sequences per microbatch. The projected weight is the first-token head output dotted with its value vector, divided by that value's squared norm. The [gradient-dynamics topic](staging/polynomial_gradient_dynamics/README.md) contains the results.

Recompute the compact metrics from the retained arrays on Kennel. Set `parent` to the training run's home-cluster directory. Its active worktree is `worktrees/poly-floor-dynamics` until close-out.

```bash
run=experiments/transformer_pp/runs/r19b266ac9624
parent=worktrees/poly-floor-dynamics/experiments/transformer_pp/runs/r119a33436bf9
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.summarize_checkpoint_sign_crossings \
  "$run" --parent "$parent" | cmp - "$run/metrics.jsonl"
```

For a fresh native capture, use a one-B200 allocation, the recorded framework commit and locked CUDA 13 environment, and both retained parent checkpoints and probe archives. [Execution source](runs/r19b266ac9624/execution_source.json) preserves the exact measurement and launcher scripts, including their SHA256 digests. Extract `scripts.measure.py.contents` into an empty output directory as `measure.py`, use the launcher's CUDA and Python environment, and run that file with the framework checkout as the working directory and `PYTHONPATH`. It verifies the packed-batch hashes and writes both native NPZ archives beside the script. The command above accepts `--artifacts` to read these files from another directory.

### Static prefactor comparison at key width four

Run `r6a0b400f4c68` is the static counterpart of the `rabfbab32a594` narrow query control
([comparison](results/pretraining/polynomial/dk_scaling/dk4/narrow_static_sos/README.md)). On Kennel, sync both locked environments
as described in [CLUSTERS.md](../../CLUSTERS.md) and submit from the committed worktree.

```bash
run=r6a0b400f4c68
sbatch --parsable --partition=standard,long --time=23:00:00 \
  --exclude=akita,mastiff,collie,samoyed,doodle,terrier,dogo \
  --gres=gpu:1 --cpus-per-task=16 --mem=128G --job-name="$run" \
  --output="experiments/transformer_pp/runs/$run/training.log" \
  --error="experiments/transformer_pp/runs/$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.static_sos_acceptance \
  "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200
```

### Sigmoid coefficients on even powers at key width four

Three Transformer++ runs vary the score and the gate initialization at the 15-layer, width-896 shape.
The [even-power comparison](results/pretraining/polynomial/dk_scaling/dk4/gated_powers/even_power_gates/README.md)
gives their scientific question and selection. The [acceptance adapter](even_gate_acceptance.py) verifies each recipe
against the query partner at key width four, tests the Mosaic kernel against FP64, and checks a full-shape training
pilot including a checkpoint restart. Each run uses one GPU on Kennel. The launch from this study worktree is

```sh
for run in rf1185ae8a89c r4ec7b748d430 r2bb06d5ee682; do
  sbatch --partition=standard --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=09:00:00 \
    --exclude=collie,doodle,mastiff,samoyed,terrier --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.even_gate_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300,H100
done
```

Dogo is eligible while its faulty H100 is occupied by the existing placeholder. See the
[Kennel cluster notes](../../CLUSTERS.md#kennel-csail).


### Gate learning rates by order for the cosine even-gate run

`r4546c6fbc1a8` is the cosine-score even-gate run `rf1185ae8a89c` with gate `r`'s learning rate at `2/r` of the
schedule (`optim.coefficient_order_learning_rate: two_over_order`), its only change, and `ra3e8edca7d94` the same
run at `r/2` (`order_over_two`)
([comparison](results/pretraining/polynomial/dk_scaling/dk4/gated_powers/even_power_gates/README.md)).
The [even-gate adapter](even_gate_acceptance.py) checks the recipe and adds the rule's CPU tests
(`test_coefficient_order_learning_rate.py`); the rule scales AdamW's completed update and adds no optimizer state.
Home cluster Kennel. The degree-eight even-gate runs trained at about 1.3 s per update, so a 6-hour limit leaves
acceptance's two-hour reserve; dogo stays excluded while no placeholder holds its faulty H100. Submit from this
worktree after committing the frozen execution set:

```sh
run=r4546c6fbc1a8  # and ra3e8edca7d94, from its own worktree
d="experiments/transformer_pp/runs/$run"
sbatch --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=6:00:00 \
  --exclude=collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$run" \
  --output="$d/training.log" --error="$d/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.even_gate_acceptance \
  "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300,H100
```

### Degree-sixteen even powers with a gated exponential

The [even-power comparison](results/pretraining/polynomial/dk_scaling/dk4/gated_powers/even_power_gates/README.md)
lists the three variants and their degree-eight controls. Their [acceptance adapter](even_gate_exp_acceptance.py)
verifies the matched recipes, tests the fused kernel on the allocated GPU and checks a full-size training pilot
and checkpoint resume. From this worktree on Kennel, submit each independent run with one GPU.

```sh
for run in rd77e8919453a r9047be7f01c3 r2572a21e0362; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=23:00:00 \
    --exclude=collie,doodle,mastiff,samoyed,terrier --job-name="$run" \
    --output="$d/training.log" --error="$d/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.even_gate_exp_acceptance \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300,H100
done
```

### Degree-eight even powers with a gated exponential

The [even-power comparison](results/pretraining/polynomial/dk_scaling/dk4/gated_powers/even_power_gates/README.md)
pairs each run with its degree-eight control without the exponential and its degree-sixteen partner. The same
[acceptance adapter](even_gate_exp_acceptance.py) verifies the recipes at degree eight and repeats the fused
kernel's GPU tests on the allocated GPU; the kernel is qualified at degree eight on B300. Dogo stays excluded
while no placeholder holds its faulty H100. From this worktree on Kennel, submit each independent run with one GPU.

```sh
for run in r0404d6d81446 rc766a892ce73 r6490cdf696da; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --partition=standard,long --gres=gpu:1 --cpus-per-task=16 --mem=128G --time=23:00:00 \
    --exclude=collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$run" \
    --output="$d/training.log" --error="$d/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.even_gate_exp_acceptance \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300
done
```

### All positive orders with sigmoid coefficients and cosine scores at key width four

At the 15-layer width-896 shape, `ra2bc8265713e` and `r1bf9c0ad2046` use orders 1–8 and 1–16,
respectively, in the [even-power cosine control's recipe](results/pretraining/polynomial/dk_scaling/dk4/gated_powers/even_power_gates/README.md).
The [acceptance adapter](cosine_all_power_acceptance.py) checks each recipe against that control, checks
the attention kernel's output and gradients against a reference on the allocated GPU, and checks the
cosine range and generated coefficients in the training pilot. Degree eight uses Mosaic. Degree sixteen
uses the fused query-polynomial backend. Each run uses one GPU on Kennel.

```bash
for run in ra2bc8265713e r1bf9c0ad2046; do
  sbatch --parsable --partition=long --time=23:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$run" \
    --output="experiments/transformer_pp/runs/$run/training.log" \
    --error="experiments/transformer_pp/runs/$run/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.cosine_all_power_acceptance \
    "experiments/transformer_pp/runs/$run/config.yaml" "$(git rev-parse HEAD)" 1 B200,B300
done
```

### Unscaled cosine for affine-tanh query polynomials at key width four

These two Kennel runs compare unscaled cosine with the learned-scale QK RMSNorm score.
Both keep the control's Q/K channel gains and RoPE, normalize the resulting directions to
unit length, and disable the learned head multiplier. They keep seed 42, the 0.001 peak LR,
the 7,570-update schedule, and the affine-tanh query coefficient generator.
[Results](results/pretraining/polynomial/dk_scaling/dk4/unscaled_cosine/README.md).

| Run | Kernel | Matched QK RMSNorm control |
| --- | --- | --- |
| `r46c9b99d3338` | Degree-eight query polynomial on the cosine score | `rd5e3ec5a4f02` |
| `r1571399b4f27` | Softplus of cosine times a degree-eight query SoS core on that same softplus input | `rabfbab32a594` |

Both run on Mosaic with max-abs head RMSNorm arithmetic. The direct query control used
plain arithmetic for the same output normalization. The [acceptance adapter](affine_query_cosine_acceptance.py)
checks the recipes against their respective controls and the pilot's raw score extrema against
the cosine bound with BF16 rounding tolerance. At width four the Mosaic query kernels are qualified
on H100 and B200 and the transformed kernels admit those alone, so the runs train on `shiba`'s B200.

```bash
for run in r46c9b99d3338 r1571399b4f27; do
  dir="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=standard,long --time=14:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=akita,collie,dogo,doodle,mastiff,samoyed,terrier --job-name="$run" \
    --output="$dir/training.log" --error="$dir/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.affine_query_cosine_acceptance \
    "$dir/config.yaml" "$(git rev-parse HEAD)" 1 B200
done
```

### Exponential on the unscaled cosine score at key width four

One Kennel run, requested 2026-11-23, gives the exponential the score of the unscaled-cosine pair above: the
exponential at `d_K` 4 (`r2739c80cc032`, best 19.190) with QK RMSNorm's rotated queries and keys unit-normalized
(`qk_norm_type: rms_norm_cosine`) and no learned head multiplier, so every score is a cosine in [-1, 1] and each
weight `e^s` lies within `e^-1` and `e`. Head RMSNorm takes the max-abs prescale. Seed 42, the 0.001 peak learning
rate, the 7,570-update schedule and every other setting are the partner's.
[Results](results/pretraining/polynomial/dk_scaling/dk4/unscaled_cosine/README.md).

| Run | Label | Kernel | Partner |
| --- | --- | --- | --- |
| `r15f803273258` | `exp-row-max-dk4-unit-cosine` | `exp(s)`, `s = cos(q, k)` | `r2739c80cc032` |

- **Acceptance.** The [adapter](exp_cosine_acceptance.py) pins the partner and admits its recipe with the three score
  settings alone; the initial parameters are the partner's without its head multipliers, bit for bit. It runs the
  fused exponential's GPU cases and the cosine tests, and holds the pilot's raw scores to the cosine bound with BF16
  rounding tolerance.
- **Time limit.** The partner trained in 2.9 h on a B300; 8 hours leave acceptance's two-hour reserve.

Submit from the study's worktree after committing the frozen execution set and checking the live standard and long
allowances, `squeue -u lucastor` and node `AllocTRES`. The fused exponential is qualified at this width on B300 and
H100, and dogo stays excluded while no placeholder holds its faulty H100:

```bash
run=r15f803273258
dir="experiments/transformer_pp/runs/$run"
sbatch --parsable --partition=standard,long --time=8:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
  --exclude=shiba,dogo,mastiff,collie,samoyed,doodle,terrier --job-name="$run" \
  --output="$dir/training.log" --error="$dir/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.exp_cosine_acceptance \
  "$dir/config.yaml" "$(git rev-parse HEAD)" 1 B300,H100
```

### Query SoS with separate negative-score branches

These five runs test how negative scores should be weighted when the positive-score kernel stays a learned degree-eight query SoS. They use the 15-layer width-896 shape, 14 heads, Q/K width 64, RoPE, QK RMSNorm with per-head scales, affine tanh query coefficients and head RMSNorm output scaling. The data, optimizer, seed and 7,570-update schedule match the full exponential-prefactor partner `r6525664e6696`. The raw query SoS partner is `reeefbcc19abf`.

For every query, let `h(s)` be its raw-score SoS. All five use `h(s)` for nonnegative scores, including its learned value at zero. For negative scores write `u = -s`. [Results](results/pretraining/alternative_attention/piecewise_kernels/negative_score_branches/split_score/README.md).

| Run | Weight for a negative score |
| --- | --- |
| `r2772a578f438` | `exp(s) h(s)` |
| `r1c5a4f7eec48` | `exp(s) h(0)` |
| `r09a659e750af` | `h(0)/D(u)` with positive quartic coefficients |
| `r8232fb2003bf` | `h(0)/D(u)` with a quartic SoS denominator |
| `r789a0220b8d8` | `h(0)/D(u)` with unrestricted quartic coefficients |

Each denominator learns four coordinates per query and head. The positive-coefficient and unrestricted variants use `D(u) = 1 + sum_r c_r u^r/r!` for orders 1–4. The former applies softplus to each generated coefficient. The SoS variant uses `D(u) = (epsilon + (1 + a u + b u^2)^2 + (c u + d u^2)^2)/(1 + epsilon)` with `epsilon = 0.0001`. Each denominator starts at the same degree-four Taylor polynomial of the exponential and has a fixed unit intercept. An unrestricted denominator can become negative or cross zero. The implementation preserves its sign and reports numerical failures at sampled poles. Periodic diagnostics record the smallest absolute denominator observed on negative scores and the fraction of absolute attention weight below scores −2 and −8.

From the sweep worktree on Kennel, with its launch commit checked out, submit one GPU per run. The launcher runs GPU qualification and a training pilot before production. All five use blocked causal strips.

```bash
launch_commit=$(git rev-parse HEAD)
for run in r2772a578f438 r1c5a4f7eec48 r09a659e750af r8232fb2003bf r789a0220b8d8; do
  run_dir="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=long --time=2-00:00:00 --gres=gpu:1 \
    --cpus-per-task=16 --mem=128G --exclude=collie,dogo,doodle,mastiff,samoyed,terrier \
    --job-name="$run" --output="$run_dir/training.log" --error="$run_dir/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.split_score_acceptance \
    "$run_dir/config.yaml" "$launch_commit" 1 B200,B300
done
```

### Query polynomial with negative-score branches at key width 64

Three Kennel runs, requested 2026-11-24, give the degree-eight query polynomial with direct coefficients the SoS
runs' first three negative-score branches above. The control is `r25fffc16c2f3` (`query-m8-dk64-w-decay`, best
14.323), whose tanh query coefficients `(b_r + a_r tanh(W_r^T x_t))/r!` start at Taylor's `T_8`; it is the SoS
control `reeefbcc19abf`'s partner. For `s >= 0` each run uses the control's `h_t(s)`; for `s < 0`:

| Run | Label | Weight for a negative score |
| --- | --- | --- |
| `r0d95b6ee7e66` | `query-m8-dk64-w-decay-negative-exp-times-query` | `exp(s) h_t(s)` |
| `r19c58fc28b21` | `query-m8-dk64-w-decay-negative-exp-times-origin` | `exp(s) h_t(0)` |
| `rdd7def8722ca` | `query-m8-dk64-w-decay-negative-positive-quartic` | `h_t(0)/D(u)` with positive quartic coefficients |

- **Recipe.** The control's, with the branch, the blocked backend's causal strips (as the SoS runs) and head
  RMSNorm's max-abs prescale. Seed 42, data order, schedule and every other setting are the control's, so the
  initial parameters are its own, bit for bit; the quartic adds its generator. `split_score.validate` admits the
  direct coefficients beside the SoS.
- **Acceptance.** The [adapter](split_score_query_acceptance.py) pins the control and admits these three branches
  alone, and the shared stages run `tests/test_split_score.py`, whose model cases cover both parameterizations.
- **Time limit.** The SoS runs took 11.0-11.2 h on a B200 (5.2 s per update); 24 hours, standard's limit, leaves
  acceptance's two-hour reserve.
- **Results.** [Negative-score branches](results/pretraining/alternative_attention/piecewise_kernels/negative_score_branches/split_score/README.md), beside the splines on the Piecewise kernels page.

```bash
launch_commit=$(git rev-parse HEAD)
for run in r0d95b6ee7e66 r19c58fc28b21 rdd7def8722ca; do
  run_dir="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=standard,long --time=24:00:00 --gres=gpu:1 \
    --cpus-per-task=16 --mem=128G --exclude=collie,dogo,doodle,mastiff,samoyed,terrier \
    --job-name="$run" --output="$run_dir/training.log" --error="$run_dir/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.split_score_query_acceptance \
    "$run_dir/config.yaml" "$launch_commit" 1 B200,B300
done
```

## Exp input to the query sum of squares

Kennel runs, requested 2026-12-06. Every sum-of-squares polynomial so far reads the raw score or its softplus. These two
read `z = e^s`, so each query's kernel is a learned mixture of exponentials, `sum_r c_r(x_t) e^(r s)`, with a
degree-eight core at Q/K width 64 and the recipe's rate.

| Run | Label | Kernel | Partner (the same recipe on another input) |
| --- | --- | --- | --- |
| `r241d84b3b149` | `query-sos-m8-exp-input-square-start-w-decay` | `h_t(e^s)` | `r41a4c74c5f58`: `h_t(softplus(s))`, 14.339 |
| `r56617bc95cc7` | `query-sos-m8-softplus-prefactor-exp-input-square-start-w-decay` | `softplus(s) h_t(e^s)` | `r41662adb22fa`: `softplus(s) h_t(s)`, 14.097 |

- **Start.** Both take the square start: the generator's bias makes every query's factors `q1 = z`, `q2 = 0.01`, so
  the kernels start at `e^(2s) + 10^-4` and `softplus(s) (e^(2s) + 10^-4)`, exponential attention at twice the score,
  with every square factor free to learn (`q2 = 0` would be a saddle that keeps `h` a single square). The Taylor start,
  `T_8(e^s)`, about `exp(e^s)`, would start them near hard-max attention. Every other initial array is the
  partner's, bit for bit, and the two runs differ in their prefactor alone.
- **Kernel.** `e^(8s)` overflows FP32 above `s = 11`, so both run the row-power shifted polynomial on its fused kernel
  (`attention_polynomial_shift: row_power`, with head RMSNorm's max-abs prescale), which takes `e^s`'s units from
  `s`. The exp prefactor is left out: `e^s h(e^s)` is itself a polynomial in `e^s`.
- **Acceptance.** The [adapter](exp_input_sos_acceptance.py) pins both partners, admits each recipe with the exp input
  alone and checks the initial arrays; acceptance runs the shifted kernel's GPU cases, its width-64 exp-input cases
  and models, and the exp-input module. On a B200 the two kernels averaged 3.6 and 6.5 s per update over their
  first few hundred updates, validation every 100 updates included.
- **Results.** [Exp input to the query sum of squares](results/pretraining/parametrizations/prefactors/exp_input_sos/README.md), on the Inputs and prefactors page.

Submit from the study's worktree after committing the frozen execution set and checking the live allowances,
`squeue -u lucastor`, node `AllocTRES` and whether jobs on dogo and mastiff can read Slurm's configuration (exclude
them otherwise, and dogo unless a job holds its faulty GPU 4). At the user's request these two run after every other
run of ours: `--nice=2147483645`, Slurm's largest, holds them at priority 1, on `long`. The launcher excludes shiba,
the B200 node, unless `--exclude` replaces its list:

```sh
for run in r241d84b3b149 r56617bc95cc7; do
  d="experiments/transformer_pp/runs/$run"
  sbatch --parsable --partition=long --time=20:00:00 --gres=gpu:1 --cpus-per-task=16 --mem=128G \
    --exclude=collie,samoyed,doodle,terrier,dogo,mastiff --nice=2147483645 \
    --export=ALL,TRANSFORMER_STALL_MINUTES=60 \
    --job-name="$run" --output="$d/training.log" --error="$d/training.log" \
    scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.exp_input_sos_acceptance \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 B300,B200,H100
done
```

## B1 polynomial attention and gated softmax

[Full B1](../../scaffolds/transformer/README.md#b1-and-gated-softmax) mixes signed
query-dependent multiples of the separately L2-scaled eighth and first powers
of a clipped score gap. Use [the recipe helper](b1_acceptance.py) for the
15-layer width-896 shape. Its `recipe("full", 6., True, 2)` defaults to fused
Triton on H100, with a learned cutoff starting at 6, peak learning rate 0.002
and microbatch 8. The other full B1 variants also default to fused attention.
Use `backend="blocked"` for a reference comparison. The eighth-power and
gated softmax controls use blocked strips. Resumptions keep the frozen backend.

For a new full B1 run, use the following commands in its own experiment worktree
after checking [Kennel availability](../../CLUSTERS.md#kennel). The example
assumes an available standard slot. Acceptance checks the pinned backbone and
dataset identities, [GPU kernel](../../scaffolds/transformer/validation/README.md#fused-full-b1-on-h100),
learning in both projections, runtime and checkpoint restoration.

```bash
set -e
python=scaffolds/transformer/.venv/bin/python
study=experiments/transformer_pp
draft=$(mktemp /tmp/b1-XXXXXXXX.yaml)
"$python" - "$draft" <<'PYTHON'
import sys
from experiments.transformer_pp.b1_acceptance import recipe
from scaffolds.transformer.configs import save_config
save_config(recipe("full", 6., True, 2), sys.argv[1])
PYTHON
run=$("$python" -m scaffolds.records create --study "$study" --config "$draft" --label b1-full-learned-r6-lr2-fused)
rm -- "$draft"
"$python" -m scaffolds.records index "$study"
git add -- "$study/sweep.yaml" "$study/runs.csv" "$run/config.yaml" "$run/record.json"
git commit -m "Freeze the full B1 training recipe on H100"
sbatch --parsable --partition=standard --time=1-00:00:00 --cpus-per-task=16 --mem=128G \
  --gres=gpu:1 --exclude=akita,shiba,collie,samoyed,doodle,terrier --job-name="$(basename "$run")" \
  --output="$run/training.log" --export=ALL,KENNEL_KEEP_CHECKPOINTS=0 \
  scaffolds/transformer/launchers/kennel.sbatch experiments.transformer_pp.b1_acceptance \
  "$run/config.yaml" "$(git rev-parse HEAD)" 1 H100
```

## Four coefficient updates per backbone update

Does faster coefficient learning improve validation perplexity? These Kennel experiments use
degree eight, the 15-layer width-896 shape, $d_K=64$ and seed 42. The schedule counts 7,570
backbone steps, with 455 warmup steps and cosine decay to one tenth of the peak rate.

| Model | Joint control | Split | Repeat | Peak LR |
| --- | --- | --- | --- | ---: |
| Static | `r9c69dd7cfc8d` | `rf642ac2eb783` | `r5d3d4361db55` | 0.001 |
| Tanh Query | `r25fffc16c2f3` | `r28dc68b54473` | `r58ffd9f90a58` | 0.001 |
| Query SoS on softplus scores with an exponential prefactor | `r39d0469cc122` | `r1bbabd7803fa` | `rb54578b6b74c` | 0.002 |

**Split** takes four AdamW coefficient steps on successive groups of 64 sequences.
**Repeat** uses the entire batch of 256 sequences four times. Both freeze the backbone
until it takes one step on the mean of the four raw backbone gradients. Each coefficient
gradient and the mean backbone gradient are clipped separately at norm 1. The logged
pre-clip norm is the maximum of these five norms. The four steps share the current
backbone LR. On validation steps, `coefficient_substeps.probe` measures loss before
and after each coefficient step on the same training and held-out batches, each of
256 sequences. Full validation uses 19 batches.

### Coefficient learning rates

The joint Query sweep scales the Adam direction of the amplitudes and offsets $(a,b)$
and the projection $W$ independently, keeping projection shrinkage fixed. The six
runs below use max-abs head RMSNorm arithmetic. Their control uses plain arithmetic.

| $(a,b)$ LR | $W$ at 0.5× | $W$ at 1× | $W$ at 2× |
| --- | --- | --- | --- |
| 0.5× | `r6191c7e4c03a` | `r0b2baa0e3efe` | — |
| 1× | `r9c369e5657d9` | `r25fffc16c2f3` (control) | `re5ef443eb902` |
| 2× | — | `r5bc3f0ec26e2` | `r4efadaa55c05` |

The tuned Split runs apply the rates below on each of four steps. Static has no
projection, so B and C coincide. In Query and SoS, decay multiplies $W$ by
$(1-0.1\eta_t)^{1/4}$ per step, matching the joint control over a batch. The original
Split and Repeat applied the full decay four times, so the tuned comparison also
changes cumulative decay.

| Setting | Coefficients | $W$ | Static | Query | SoS |
| --- | ---: | ---: | --- | --- | --- |
| B | 0.5× | 0.25× | `r003b246411ba` | `rec86efab512a` | `r13a8f9f3a674` |
| C | 0.5× | 0.125× | Same as B | `re28074119f7e` | `rfed49c7c190d` |
| D | 0.25× | 0.5× | `r8ca3d155e2bb` | `r5fc7943c175b` | `r31b5db91afcc` |
| E | 0.125× | 0.5× | `r02dd54779ebf` | `r86a664aa80f9` | `rdf78b58d63a2` |

### Kennel training and qualification

The commands below document initial submissions from separate frozen worktrees.
Each group names its source commit. Use fresh IDs for new executions. The joint sweep used [shared acceptance](acceptance.py).
[Four-step acceptance](coefficient_substeps_acceptance.py) also checks the control recipe,
Mosaic backend, optimizer tests, pilot update counts and five finite losses per probe.
Both check checkpoint resumption. The original six runs and tuned Query Split captured
gradient events. The joint sweep and tuned Static and SoS did not. The tuned Static and SoS runs used
shared scratch for pilot and training checkpoints and retired the weights after
verified evaluation. Earlier runs kept intermediate checkpoints on home.

```bash
submit_coefficient_diagnostic() {
  local run=$1 partition=$2 hours=$3 gpus=$4 module=$5
  local d="experiments/transformer_pp/runs/$run"
  shift 5
  sbatch --parsable --partition="$partition" --time="$hours:00:00" --gres=gpu:1 \
    --cpus-per-task=16 --mem=128G --job-name="$run" --output="$d/training.log" --error="$d/training.log" "$@" \
    scaffolds/transformer/launchers/kennel.sbatch "experiments.transformer_pp.$module" \
    "$d/config.yaml" "$(git rev-parse HEAD)" 1 "$gpus"
}

# Original Split and Repeat, 805ac87c7
four=coefficient_substeps_acceptance
stall=--export=ALL,TRANSFORMER_STALL_MINUTES=60
exclude=--exclude=collie,dogo,doodle,samoyed,terrier
for run in rf642ac2eb783 r28dc68b54473; do submit_coefficient_diagnostic "$run" standard 24 B300 "$four" "$stall" "$exclude,mastiff,shiba"; done
for run in r5d3d4361db55 r58ffd9f90a58; do submit_coefficient_diagnostic "$run" long 48 B300 "$four" "$stall" "$exclude,mastiff,shiba"; done
submit_coefficient_diagnostic r1bbabd7803fa long 24 B200 "$four" "$stall" "$exclude,mastiff,akita"
submit_coefficient_diagnostic rb54578b6b74c long 48 B200 "$four" "$stall" "$exclude,mastiff,akita"

# Joint Query, b78aaa26a
for run in r0b2baa0e3efe r6191c7e4c03a; do submit_coefficient_diagnostic "$run" standard 24 B200,B300,H100 acceptance "$exclude"; done
for run in r5bc3f0ec26e2 r4efadaa55c05 re5ef443eb902 r9c369e5657d9; do
  submit_coefficient_diagnostic "$run" long 24 B200,B300,H100 acceptance "$exclude"
done

# Tuned Query Split, a839ca2c2
for run in rec86efab512a re28074119f7e; do submit_coefficient_diagnostic "$run" standard 24 B200,B300 "$four" "$stall" "$exclude,mastiff"; done
for run in r5fc7943c175b r86a664aa80f9; do submit_coefficient_diagnostic "$run" long 24 B200,B300 "$four" "$stall" "$exclude,mastiff"; done

# Tuned Static and SoS Split, a6cad7885
scratch=(--nodes=1 --exclude=collie,mastiff,doodle,samoyed,terrier --requeue --open-mode=append "$stall,KENNEL_KEEP_CHECKPOINTS=0")
for run in r003b246411ba r8ca3d155e2bb r02dd54779ebf; do
  submit_coefficient_diagnostic "$run" long 24 H100 "$four" --nodelist=dogo "${scratch[@]}"
done
for run in r13a8f9f3a674 rfed49c7c190d r31b5db91afcc rdf78b58d63a2; do
  submit_coefficient_diagnostic "$run" long 24 B200 "$four" --nodelist=shiba "${scratch[@]}"
done
```

### Split query near updates 598 and 603

The [replays](staging/query_split_spikes/README.md) use the original batches, random
keys and pre-update states from `r28dc68b54473` at steps 597 and 602. `r63edab72ee89`
separates the effects of the two parameter groups and locates the contributing heads.
`r3a6cd945f4d2` recomputes only the backbone gradient at update 598 using the coefficients
from step 597 across all four groups, then resumes Split through step 1,000. `rbbd5bbb6875a`
blocks the gradient through the identified head output before RMSNorm at each spike,
keeping the forward pass and coefficient updates fixed.

GPU replay requires the parent's `checkpoints/gradient_events/{598,603}` and one B300.
The figure regenerates from committed measurements alone. Set `PARENT` to the absolute
parent run directory and `LOCALIZATION` to the completed `r63edab72ee89` directory.

```bash
submit_query_spike_replay() {
  local run=$1 partition=$2
  local d="experiments/transformer_pp/runs/$run"
  shift 2
  sbatch --parsable --partition="$partition" --nodelist=akita --gres=gpu:1 \
    --cpus-per-task=16 --mem=128G --time=02:00:00 --job-name="$run" \
    --output="$d/training.log" --error="$d/training.log" \
    experiments/transformer_pp/query_spike_replay.sbatch "$d" "$PARENT" "$(git rev-parse HEAD)" "$@"
}
# 036fc8752
submit_query_spike_replay r63edab72ee89 standard
submit_query_spike_replay r3a6cd945f4d2 standard
# eb16006f8, after localization
submit_query_spike_replay rbbd5bbb6875a long --localization "$LOCALIZATION"
```
