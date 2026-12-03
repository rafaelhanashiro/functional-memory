# Bottom-up attention experiments

This study uses synthetic next-token tasks to test which properties of the data make an attention weighting function useful. The [results collection](../../results/bottom_up/README.md) indexes the questions and their measurements. Every execution has an ID in the [run index](runs.csv).

## Token-pair lookup

Does reversing a query pair cause a trained causal Transformer to reverse the sign of its attention score, either within the pair or when retrieving its stored value?

Each sequence contains four three-token records, followed by a lookup marker, the two query symbols, an answer cue, and the answer value. Four randomly sampled symbols form a rectangle of four distinct unordered pairs. Every symbol occurs in two records. Each record gets a distinct random value, and records are independently oriented and shuffled. Guessing a uniformly selected stored value succeeds 25% of the time. In the mixed-order condition, knowing just one queried symbol narrows the answer to two records.

The ordered corpus always queries a pair in its stored order. The mixed corpus uses the same records, labels, and target indices and reverses half the queries in expectation. The loss covers all 16 next-token predictions in each sequence. The models learn their token embeddings, Q, K, V, and all other trainable parameters end to end. Each condition trains both ordinary softmax and normalized learned degree-four polynomial attention with a per-head sum-of-squares parameterization. All four runs use seed 0, three layers of width 64, four heads, RoPE, and 4,000 updates of 128 examples each. The study's source of exact settings is each run's config.

## Redundant and independent tag evidence

Can a causal language model learn whether a second matching tag changes a record's relevance? Each context contains the four tag sets ∅, A, B and AB in random order, each paired with a distinct color drawn from twelve possible colors. A query token specifies A, B or AB. The next token is the color of a record sampled in proportion to its weight. On the redundant rule, zero, one and two matches have weights 1, 9 and 9. On the independent rule they have weights 1, 3 and 9. The two corpora share the contexts, and the loss covers all nine next-token targets per sequence.

Each rule trains one unnormalized exponential and one unnormalized learned degree-four polynomial, both with per-head RMSNorm output scaling. Each polynomial head learns a static sum of squares, with separate parameters at each layer and head. All four runs learn Q and K end to end with RoPE and QK RMSNorm. They use seed 0, three layers of width 64, four heads, two QK channels and sixteen value channels per head. Training takes 16,000 updates of 64 sequences. Every 1,000 updates, selection uses full-sequence loss on 4,096 validation rows. The [tag evidence comparison](../../results/bottom_up/tag_evidence/README.md) measures held-out next-token probabilities.

## Reproduction on Kennel

Use an experiment worktree. Rebuild the selected task's corpora at the path in its recipes using the worktree's locked environment.

```bash
uv sync --project scaffolds/transformer --locked --extra cuda --link-mode hardlink
python_cmd=scaffolds/transformer/.venv/bin/python
"$python_cmd" -m scaffolds.transformer.data.corpora.pair_lookup.build "$HOME/datasets/pair_lookup_v1"
"$python_cmd" -m scaffolds.transformer.data.corpora.tag_evidence.build "$HOME/datasets/tag_evidence_v1"
"$python_cmd" -m pytest -q experiments/bottom_up/tests
```

Allocate a new run ID per fresh execution with `python -m scaffolds.records create --study experiments/bottom_up --config <existing-config.yaml> --label <label>`, then commit the new recipes and membership. Submit each run separately from that worktree, with the partition selected under the live Kennel allowances. The following command requests an A6000 on `doodle`. Its current system driver is documented in [CLUSTERS.md](../../CLUSTERS.md).

```bash
job_prefix=tags  # Use lookup for the token-pair study.
run="experiments/bottom_up/runs/${run_id:?Set run_id to the newly allocated ID}"
sbatch --partition="$partition" --nodelist=doodle --gres=gpu:1 \
  --cpus-per-task=8 --mem=48G --time=08:00:00 --job-name="${job_prefix}-${run##*/}" \
  --exclude=collie,mastiff --output="$run/training.log" \
  scaffolds/transformer/launchers/kennel.sbatch experiments.bottom_up.acceptance \
  "$run/config.yaml" "$(git rev-parse HEAD)" 1 A6000
```

The launcher qualifies the model and hardware, runs the shared next-token trainer, and retains the checkpoint with the lowest full-sequence validation loss. The comparisons report held-out answers and head measurements for [token-pair retrieval](../../results/bottom_up/pair_lookup/README.md) and [tag evidence](../../results/bottom_up/tag_evidence/README.md). Each task's builder and split manifests define its data. [Token-pair corpus](../../scaffolds/transformer/data/corpora/pair_lookup/) · [Tag-evidence corpus](../../scaffolds/transformer/data/corpora/tag_evidence/)

## Learning a curve from three fixed scores

A single head receives scores 0, 1 and 2 with three distinct colors assigned to them in a random permutation. Its three normalized weights give the next-color probabilities directly. We fit either the learned positive scale of an exponential or five static degree-four polynomial factors with the same sum-of-squares parameterization and Taylor initialization used by the tag-evidence model. There are no trainable embeddings, Q/K projections, value gains or output classifier. Each update sees sampled next colors. Exact population KL is evaluated separately on all three probabilities. The target weights, optimizer, seed, training-stream hash and evaluation cadence are recorded in each recipe. [Fixed-score results](../../results/bottom_up/fixed_scores/README.md)

Each rule uses three independently seeded training streams with 128,000 examples per stream. Exp and polynomial heads use identical data within each seed and rule. One run takes one GPU on Kennel. Reuse the locked worktree environment described above. To allocate and launch a fresh execution of a recipe, use the following commands from the worktree root, substituting a selected template ID and a label for the new execution. Commit all new recipes and membership before submitting the first run.

```bash
python_cmd=scaffolds/transformer/.venv/bin/python
run=$("$python_cmd" -m scaffolds.records create --study experiments/bottom_up \
  --config "experiments/bottom_up/runs/$template_id/config.yaml" --label "$label")
# After freezing the recipes and the study membership in a commit
sbatch --partition="$partition" --job-name="${run##*/}" --output="$run/training.log" \
  experiments/bottom_up/fixed_scores.sbatch "$run" "$(git rev-parse HEAD)"
```

The launcher checks the frozen execution set and runs the head-specific tests on the allocated GPU. The generated stream is verified against its recipe. A requeue can replay this short fit from its seed. The retained evaluation checkpoint has the lowest exact population KL among the scheduled evaluations, including initialization.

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

## Position-based color games with a one-layer Transformer++

Three color tokens, in a random permutation, are followed by DRAW and one sampled answer color. The probabilities of selecting the first, second and third colors are proportional to (1, 9, 9) or (1, 3, 9). The model receives the four token IDs, with no supplied attention scores. A causal Transformer++ block learns Q, K, V, embeddings, residual projections, the SwiGLU network and the vocabulary readout using all four next-token losses. The shape is one layer, width 64, one head with 64 Q/K and value channels, and SwiGLU width 192. Both heads use RoPE, QK RMSNorm with a learned score scale, unnormalized weights and per-head RMSNorm output scaling. The two attention operations are exponential and static degree-four sum-of-squares polynomial initialized to the Taylor curve. Transformer++ precision, weight initialization and AdamW settings are used with the color task's schedule and data. See the [controlled comparison](../../results/bottom_up/one_head_games/README.md).

The two mechanisms share each seed's shuffled color orders and answer draws. The main comparison uses up to 16,000 updates of 64 examples per run, with 1,024,000 packed training rows per rule and seed. Every 200 updates we evaluate the population across all six orders, including the probability of predicting DRAW as the answer. The preregistered stopping test requires KL at most 0.001 nats averaged over orders and absolute error at most 0.01 for every token on every order, for five consecutive lower-rate checks. After 240 warmup steps, the learning rate decays from 0.001 to 0.0001 by step 8,000. It stays at 0.0001 until step 12,000, then drops to 0.00001 if needed. Earliest stop is step 9,000. The retained checkpoint minimizes exact answer KL, latest on a tie. Exact full-sequence NLL is recorded independently. Kernels, pre-RMS weights and output probabilities are measured at the terminal and validation-best steps.

The independent-rule seed 1 follow-up trains both mechanisms from initialization with a cap of 48,000 updates. Both use the separate 3,072,000-row `independent/seed_1/train_48000` split and the same independent-rule evaluation split. The first 1,024,000 training rows match the 16,000-update stream byte-for-byte. Both budgets use identical learning rates at every overlapping step, including 0.00001 from update 12,001 onward. The longer budget keeps that rate through convergence or the cap, with the same stopping test and checkpoint selection. [Exponential recipe](runs/r91a7eda822db/config.yaml) · [Polynomial recipe](runs/r336a937c56d6/config.yaml)

Use the worktree environment described above. The first builder command creates or verifies all main splits. The second creates or verifies the separate extended stream, checking its prefix against the original packed rows. Each build checks the data against the committed shard hashes. Allocate a fresh ID from the selected config, pin the SHA256 of both the train and eval manifests in `record.json` under `dataset_manifest_sha256`, and pin the corresponding complete NumPy shard hashes under `dataset_shard_sha256`. The launcher checks all four hashes at each start. Commit the frozen set before submitting and choose the Kennel partition under the live GPU allowances. [Manifests](../../scaffolds/transformer/data/corpora/one_head_games/) · [Shard hashes](../../scaffolds/transformer/data/corpora/one_head_games/construction.json)

```bash
py=scaffolds/transformer/.venv/bin/python
"$py" -m scaffolds.transformer.data.corpora.one_head_games.build "$HOME/datasets/one_head_games_v1"
"$py" -m scaffolds.transformer.data.corpora.one_head_games.build "$HOME/datasets/one_head_games_v1" --extended
sbatch -p "$partition" --job-name="$run_id" --output="experiments/bottom_up/runs/$run_id/training.log" \
  experiments/bottom_up/one_head_games.sbatch "experiments/bottom_up/runs/$run_id" "$(git rev-parse HEAD)"
```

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

Each model learns both games from sampled five-token sequences. Three colors appear in a uniformly random order. An independently sampled fourth token chooses which law generates the fifth token. DRAW_A assigns the three positions weights (1, 9, 9) and DRAW_B assigns (1, 3, 9). Both queries are equally likely. The same Transformer++ shape and optimizer as in the single-query color experiment isolate the effect of the new query. Each exponential and polynomial pair sees the same stream within its seed. [Results and run selection](../../results/bottom_up/two_query_games/README.md)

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
