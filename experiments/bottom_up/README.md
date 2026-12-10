# Bottom-up attention experiments

This study uses synthetic next-token tasks to test which properties of the data make an attention weighting function useful. The [results collection](../../results/bottom_up/README.md) indexes the questions and their measurements. Every execution has an ID in the [run index](runs.csv).

## Worktree environment

From the worktree root, run `uv sync --project scaffolds/transformer --locked --extra cuda --link-mode hardlink` and use `scaffolds/transformer/.venv/bin/python` for the study commands.

## Fixed-polynomial teachers

To isolate kernel shape from multi-head cancellation and high-degree random-coefficient saddles, this paired comparison uses two-layer, one-head Transformer++ models (`hidden_size = 32`, `qk_head_dim = 4`, `value_head_dim = 32`, SwiGLU width 96, vocabulary 64, context 64, degree 4 for polynomial students, per-head RMSNorm). Within each seed (11, 23, 37), three frozen teachers share the same backbone (verified by a parameter hash): fixed linear `p(s) = s` (`[0, 1, 0, 0, 0]`), fixed concave signed `p(s) = 1 + s - s^2` (`[1, 1, -1, 0, 0]`), and the paired exponential control, all sampled at temperature `0.05` (`16,777,216` training tokens across 262,144 sequences, plus 512 validation and 512 test sequences). Both student families train by next-token prediction from standard initialization (`transformer_reference`, Taylor initialization for per-head polynomial coefficients, student seed equal to teacher seed plus 1,000) for 8,192 AdamW updates of 32 sequences (`lr = 0.003` cosine-decayed to `0.0003` over 8,192 updates, `warmup_steps = 100`, `weight_decay = 0.01`). The [results collection](../../results/bottom_up/random_teacher/README.md) evaluates exact conditional KL on held-out test prefixes.

Use the locked Transformer CUDA environment in the study worktree. Build the corpora outside the repository, allocate fresh student IDs from the selected configs, commit the recipes and study membership, and submit each job separately on Kennel (`RANDOM_TEACHER_PYTHON` can select a node-local locked environment):

```bash
sbatch -p "$partition" experiments/bottom_up/random_teacher.sbatch build "$(git rev-parse HEAD)" \
  "$narrow_dataset_root" "$family" "$seed" --temperature 0.05 --num-layers 2 --degree 4 \
  --hidden-size 32 --num-heads 1 --qk-head-dim 4 --value-head-dim 32 --intermediate-size 96 \
  --vocab-size 64 --fixed-coefficients 0,1,0,0,0 --full-budget
sbatch -p "$partition" --job-name="$run_id" --output="experiments/bottom_up/runs/$run_id/training.log" \
  experiments/bottom_up/random_teacher.sbatch train "$(git rev-parse HEAD)" "experiments/bottom_up/runs/$run_id"
```

Omit `--fixed-coefficients` for the paired exponential control, or pass `1,1,-1,0,0` for the concave signed teacher. The run record pins the train, validation and test manifests; the corpus builder checks its cached decoder against a native full-sequence forward pass at every position on each split, and the first training segment audits checkpoint roundtrip parity. [Corpus manifests and construction](../../scaffolds/transformer/data/corpora/random_teacher_v1/README.md) · [Fixed linear selection](../../results/bottom_up/random_teacher/narrow_l2_linear.yaml) · [Fixed concave selection](../../results/bottom_up/random_teacher/narrow_l2_concave.yaml)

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

## Continuous state tracking (LDS) and in-context regression

Five sweeps test scaled-down Transformer++ models (`num_layers = 4`, RoPE `theta = 10000`, QK RMSNorm with learned per-head scale, `transformer_truncated_reference` init) with linear continuous input/output projections and MSE loss across seven tasks (`lds`, `switching_lds`, `mixed_poly_ds`, `icl_linear`, `icl_quadratic`, `icl_rbf`, `icl_mixed`), four mechanisms (`static` degree-4, `query` tanh degree-4, unnormalized `exp` with `head_rms_norm`, and normalized `softmax`), and two seeds (`11`, `23`):

1. **Diagonal 1×-data sweep (144 runs):** `qk_head_dim = value_head_dim = 64`, `num_heads ∈ {1, 2, 4}` paired with widths `{64, 128, 256}` and SwiGLU `{192, 384, 640}`, 15,000 AdamW updates of 64 fresh sequences (`lr = 1e-3 → 1e-4`, `warmup = 300`, `wd = 0.01`, `T = 64`, FP32 on blocked causal strips). [Results and selection](../../results/bottom_up/continuous_icl_lds/README.md)
2. **2D `(d × H)` 4×-data sweep (432 runs):** fixed `intermediate_size = 384`, crossing `hidden_size ∈ {64, 128, 256}` × `num_heads ∈ {1, 2, 4}` with `qk_head_dim = value_head_dim = hidden_size / num_heads`, trained for 60,000 AdamW updates of 64 fresh sequences (3.84M sequences/run) with a lower LR floor (`lr = 1e-3 → 1e-5`, `warmup = 300`, `wd = 0.01`, `eval_every = 3000`, `ckpt_every = 15000`, `T = 64`, FP32 on blocked causal strips). [Results and selection](../../results/bottom_up/continuous_icl_lds_2d/README.md)
3. **Large-$T$ LDS sweep (244 runs + 16 shared `T = 64` controls = 260 runs):** full 2D `(d × H)` `T = 512` grid (180 runs: `d ∈ {64, 128, 256}` × `H ∈ {1, 2, 4}`, `d_K = d_V = d / H`, `SwiGLU = 384`, 4 mechanisms, 5 seeds `11, 23, 37, 53, 71`) plus `T = 256` and `T = 64` horizon-scaling controls (80 runs at `d = 64, H = 1` and `d = 256, H = 4`), trained for 30,000 updates of 32 fresh sequences at `T ∈ {256, 512}` (`lr = 1e-3 → 1e-5`, `eval_every = 5000`, `ckpt_every = 15000`, `max_seq_len = T`). [Results and selection](../../results/bottom_up/lds_t512/README.md)
4. **Large-$T$ switching-LDS sweep (88 runs):** matching 2D `(d × H)` `T = 512` grid (72 runs) plus `T = 256` horizon-scaling controls (16 runs at `d = 64, H = 1` and `d = 256, H = 4`) on `switching_lds`, trained with the same 30,000-update × 32-sequence recipe (`lr = 1e-3 → 1e-5`, `eval_every = 5000`, `ckpt_every = 15000`, `max_seq_len = T`). [Results and selection](../../results/bottom_up/switching_lds_t512/README.md)
5. **Large-$T$ mixed-degree Chebyshev DS sweep (260 runs):** matching 2D `(d × H)` `T = 512` grid (180 runs, 5 seeds `11, 23, 37, 53, 71`) plus matched `T = 64` and `T = 256` horizon-scaling controls (80 runs at `d = 64, H = 1` and `d = 256, H = 4`) on `mixed_poly_ds` ($x_{t+1} = r\, U_k(W \hat{x}_t) + w_t$ on $\mathbb{R}^4$, per-sequence $k \in \{1, 2, 3\}$), trained with the same 30,000-update × 32-sequence recipe (`lr = 1e-3 → 1e-5`, `eval_every = 5000`, `ckpt_every = 15000`, `max_seq_len = 128` for `T = 64` and `T` for `T ∈ {256, 512}`). [Results and selection](../../results/bottom_up/mixed_poly_ds_t512/README.md)

```bash
sbatch -p "$partition" --exclude=collie,mastiff,dogo,doodle \
  --job-name="$run_id" --output="experiments/bottom_up/runs/$run_id/training.log" \
  experiments/bottom_up/continuous_icl.sbatch "experiments/bottom_up/runs/$run_id" "$(git rev-parse HEAD)"
```
