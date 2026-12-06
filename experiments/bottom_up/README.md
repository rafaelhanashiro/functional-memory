# Bottom-up attention experiments

This study uses synthetic next-token tasks to test which properties of the data make an attention weighting function useful. The [results collection](../../results/bottom_up/README.md) indexes the questions and their measurements. Every execution has an ID in the [run index](runs.csv).

## Worktree environment

From the worktree root, run `uv sync --project scaffolds/transformer --locked --extra cuda --link-mode hardlink` and use `scaffolds/transformer/.venv/bin/python` for the study commands.

## Random Transformer teachers

Can a student with a static signed polynomial fit tokens from a polynomial teacher better than an exponential student can? Three independent seeds (11, 23 and 37) each give a frozen polynomial teacher and a paired exponential teacher. The paired teachers have identical embeddings, projections, normalization gains, feed-forward weights and vocabulary readout, verified by a parameter hash. Each polynomial head independently draws all five ordinary-power coefficients of its quartic from the uniform distribution on [-1, 1]. These coefficients are input-independent. Signed attention outputs are scaled by per-head RMSNorm. Next tokens are sampled from the usual vocabulary softmax at temperature one.

Both student families use 3 layers of width 128, 4 heads with 32 Q/K and value channels, SwiGLU width 384, RoPE, QK RMSNorm, context 64 and 128 token IDs, matching the teachers. The static student learns direct coefficients from Taylor initialization. Both students learn their own embeddings, Q/K/V, MLPs and readout. Their initialization seed is the teacher seed plus 1,000. Each student sees the same stream as its partner, training on 65,536 fresh sequences and 4,194,304 predicted tokens. Each sequence starts with a uniformly drawn token and includes 64 subsequent teacher draws. The optimizer receives the sampled tokens only. Validation and test use separate streams of 512 sequences each. The best retained checkpoint uses validation next-token NLL. The [results collection](../../results/bottom_up/random_teacher/README.md) evaluates exact conditional KL on held-out test prefixes.

Use the locked Transformer CUDA environment in the study worktree. The corpus job writes its generated splits outside the repository. For the selected teacher families and seeds, submit the builder with the commit containing the corpus source. Then allocate fresh student IDs from the selected student configs, commit the recipes and the study membership, and submit each job separately on Kennel.

```bash
dataset_root=/data/cl/u/rafah/home/datasets/random_teacher_v1
sbatch -p "$partition" experiments/bottom_up/random_teacher.sbatch build "$(git rev-parse HEAD)" "$dataset_root" "$family" "$seed"
sbatch -p "$partition" --job-name="$run_id" --output="experiments/bottom_up/runs/$run_id/training.log" \
  experiments/bottom_up/random_teacher.sbatch train "$(git rev-parse HEAD)" "experiments/bottom_up/runs/$run_id"
```

The run record pins the train, validation and test manifests; a fresh run must record those hashes before launch. The corpus builder checks its cached decoder against a native full-sequence forward pass at every position on each split. The student uses the shared next-token trainer and checkpoints. Its first training segment checks live parameters and optimizer moments against a checkpoint roundtrip. The teacher is rebuilt with the recorded parameter hash for evaluation.

### Continuing the random teacher fits

All twelve students continue from their individual update-2,048 checkpoints. The child recipe pins its parent config, data identity and checkpoint. The shared trainer verifies that the extended training corpus starts with the original checksummed shards and that validation uses the parent's manifest. It restores the parameters, Adam moments, optimizer count and data position. Each pair reads its shared teacher's fresh shard exactly once, starting at sequence 65,536. The learning rate stays at the parent's terminal value of 0.0001 through update 8,192. The continuation records held-out KL at cumulative updates 2,048, 4,096, 6,144 and 8,192. At the first point it verifies that the per-position KL matches the parent's terminal result.

Generate the new training shard for each teacher. The old training, validation and test files remain the inputs to the original study.

```bash
sbatch -p "$partition" experiments/bottom_up/random_teacher.sbatch build "$(git rev-parse HEAD)" \
  "$dataset_root" "$family" "$seed" --extend
```

Use the same student launch command above with the child run ID. On Kennel, `RANDOM_TEACHER_PYTHON` can select this worktree's locked node-local environment. [Continuation selection](../../results/bottom_up/random_teacher/extension.yaml)

### Sampling at temperature 0.1

The same six frozen teachers sample fresh sequences using softmax of their final vocabulary logits divided by 0.1. For each teacher, two freshly initialized students learn by ordinary next-token prediction, with the same architecture, student seeds, batch size, learning rates and cumulative checkpoints as the temperature-1 comparison. The cosine schedule ends at update 2,048 and holds 0.0001 through update 8,192. The common training corpus contains 16,777,216 target tokens per student. Evaluation uses the temperature-0.1 teacher distribution and the student's ordinary predictive distribution over the same 32,768 held-out prefixes for each pair. The context-independent baseline uses token counts from training targets with one added count per vocabulary item.

```bash
sbatch -p "$partition" experiments/bottom_up/random_teacher.sbatch build "$(git rev-parse HEAD)" \
  "$cold_dataset_root" "$family" "$seed" --temperature 0.1 --full-budget
```

Use the student launch command above with the selected run IDs. [Temperature-0.1 selection](../../results/bottom_up/random_teacher/temperature_01.yaml)

## Switching the rule with a query token

Each model learns both games from sampled five-token sequences. Three colors appear in a uniformly random order. An independently sampled fourth token chooses which law generates the fifth token. DRAW_A assigns the three positions weights (1, 9, 9) and DRAW_B assigns (1, 3, 9). Both queries are equally likely. Both attention mechanisms use one Transformer++ layer and head, width 64, and a SwiGLU intermediate width of 192. Each exponential and polynomial pair sees the same stream within its seed. [Results and run selection](../../results/bottom_up/two_query_games/README.md)

One run uses one A6000 on Kennel. Batch size is 64 and the budget is 48,000 updates. AdamW uses 240 warmup updates, cosine decay to 0.0001 by update 8,000, and 0.00001 after update 12,000. Every 200 updates the model is evaluated on all twelve prompts. To stop, each rule must have mean answer KL at most 0.001 nats and every predicted token probability must be within 0.01 of its target for five consecutive lower-rate evaluations. The validation-best checkpoint minimizes mean answer KL across the two rules, choosing the latest on a tie. The terminal probabilities are stored independently.

Two original runs reached the 48,000-update budget. The exponential seed-2 and polynomial seed-1 follow-ups restart from their original seeds. They use byte-identical training examples and the original learning rate through 48,000 updates, then fresh samples at 0.000002 if needed. The follow-up budget is 96,000 updates and the stopping criterion is unchanged. The study records their trajectories separately.

From the worktree root, rebuild or verify the corpus shards, then submit each registered recipe from its frozen commit. Allocate fresh IDs for new executions. [Corpus manifests and construction](../../scaffolds/transformer/data/corpora/two_query_games/README.md)

```bash
py=scaffolds/transformer/.venv/bin/python
"$py" -m scaffolds.transformer.data.corpora.two_query_games.build "$HOME/datasets/two_query_games_v1"
sbatch -p "$partition" --job-name="$run_id" --output="experiments/bottom_up/runs/$run_id/training.log" \
  experiments/bottom_up/two_query_games.sbatch "experiments/bottom_up/runs/$run_id" "$(git rev-parse HEAD)"
```

### Two layers and degree eight

The smaller random-teacher comparison uses two layers of width 128, four heads of width 32, and feed-forward width 384. Each polynomial teacher draws nine ordinary-power coefficients independently from the uniform distribution on [−1, 1] for each of its eight heads. The matched static polynomial student has 459,856 parameters and the exponential student has 459,784. The exponential and polynomial teachers for each seed share the same backbone. The sampling temperature, vocabulary, sequence length, seeds, optimizer, 16.78M target-token budget and evaluation checkpoints follow the temperature-0.1 comparison above.

```bash
sbatch -p "$partition" experiments/bottom_up/random_teacher.sbatch build "$(git rev-parse HEAD)" \
  "$two_layer_dataset_root" "$family" "$seed" --temperature 0.1 --num-layers 2 --degree 8 --full-budget
```

Launch both student families per teacher with the same training command above. [Two-layer degree-eight selection](../../results/bottom_up/random_teacher/two_layer_degree_8.yaml)

### Narrow two-layer fixed-polynomial teachers

To isolate kernel shape from multi-head cancellation and high-degree random-coefficient saddles, this paired comparison uses two-layer, one-head Transformer++ models (`hidden_size = 32`, `qk_head_dim = 4`, `value_head_dim = 32`, SwiGLU width 96, vocabulary 64, context 64, degree 4 for polynomial students). Within each seed (11, 23, 37), three teachers share the same backbone: fixed linear `p(s) = s` (`[0, 1, 0, 0, 0]`), fixed concave signed `p(s) = 1 + s - s^2` (`[1, 1, -1, 0, 0]`), and the paired exponential control, all sampled at temperature `0.05` (`16,777,216` training tokens). Both student families train from standard initialization (`transformer_reference`, Taylor initialization for per-head polynomial coefficients) for 8,192 AdamW updates of 32 sequences (`lr = 0.003` cosine-decayed to `0.0003` over 8,192 updates, `warmup_steps = 100`, `weight_decay = 0.01`).

```bash
sbatch -p "$partition" experiments/bottom_up/random_teacher.sbatch build "$(git rev-parse HEAD)" \
  "$narrow_dataset_root" "$family" "$seed" --temperature 0.05 --num-layers 2 --degree 4 \
  --hidden-size 32 --num-heads 1 --qk-head-dim 4 --value-head-dim 32 --intermediate-size 96 \
  --vocab-size 64 --fixed-coefficients 0,1,0,0,0 --full-budget
```

Omit `--fixed-coefficients` for the paired exponential control, or pass `1,1,-1,0,0` for the concave signed teacher. [Fixed linear selection](../../results/bottom_up/random_teacher/narrow_l2_linear.yaml) · [Fixed concave selection](../../results/bottom_up/random_teacher/narrow_l2_concave.yaml)

## Drawing colors from bit-pattern matches

Each prompt contains three records in shuffled order, one per color, followed by a four-bit query. Each record carries a distinct four-bit key. The answer is a sampled color token. With m matching bits, the both-extremes rule assigns a key weight 1 + 2(m − 2)² and the monotone control assigns 3^(m/2). Both give the strongest key up to nine times as much weight as the weakest. The rules use separate models. Within each seed all four runs share the same contexts and uniform random draws, and both attention models see identical token sequences for a given rule. [Comparison and selection](../../results/bottom_up/bit_pattern_games/README.md)

Both one-layer, one-head Transformer++ models have hidden and head width 64 and SwiGLU width 192. The input embeddings combine learned color or query offsets with four learned vectors shared by records and queries, one signed contribution per bit. Exponential and learned static degree-four polynomial attention each use unnormalized weights and per-head RMSNorm. Training uses ordinary full-vocabulary next-token loss on all four transitions. Each run gets 32,000 AdamW updates of 64 sequences, with 240 warmup updates, peak learning rate 0.001, cosine decay to 0.00001 and evaluation every 2,000 updates. Three seeds pair the comparisons.

For every query, training uses twelve keys and withholds four. We test prompts with all three records drawn from the four unseen keys for that query. The seen-pair validation set matches the distribution of match counts across records. Each split has 2,304 prompts, evaluated against the exact next-color probabilities. The primary comparison uses terminal held-out answer KL; checkpoint selection uses the lowest seen-pair answer KL, choosing the latest step on a tie. The held-out labels never enter training or checkpoint selection. [Corpus construction and manifests](../../scaffolds/transformer/data/corpora/bit_pattern_games/README.md)

Run from the experiment worktree on Kennel with the locked Transformer environment and one A6000 per run. Allocate fresh IDs for new executions and submit each frozen recipe independently.

```bash
py=scaffolds/transformer/.venv/bin/python
"$py" -m scaffolds.transformer.data.corpora.bit_pattern_games.build "$HOME/datasets/bit_pattern_games_v1"
sbatch -p "$partition" --job-name="$run_id" --output="experiments/bottom_up/runs/$run_id/training.log" \
  experiments/bottom_up/bit_pattern_games.sbatch "experiments/bottom_up/runs/$run_id" "$(git rev-parse HEAD)"
```
