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

Allocate a new run ID per fresh execution with `python -m scaffolds.records create --study experiments/bottom_up --config <existing-config.yaml> --label <label>`, then commit the new recipes and membership. Submit each run separately from that worktree, with the partition selected under the live Kennel allowances. The following command uses the A6000 allocation and driver library path used for this pilot.

```bash
job_prefix=tags  # Use lookup for the token-pair study.
run="experiments/bottom_up/runs/${run_id:?Set run_id to the newly allocated ID}"
sbatch --partition="$partition" --nodelist=doodle --gres=gpu:1 \
  --cpus-per-task=8 --mem=48G --time=08:00:00 --job-name="${job_prefix}-${run##*/}" \
  --export=ALL,LD_LIBRARY_PATH=/data/cl/u/rafah/home/.cache/nvidia-driver-libs/620.70.06 \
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
  --export=ALL,LD_LIBRARY_PATH=/data/cl/u/rafah/home/.cache/nvidia-driver-libs/620.70.06 \
  experiments/bottom_up/fixed_scores.sbatch "$run" "$(git rev-parse HEAD)"
```

The launcher checks the frozen execution set and runs the head-specific tests on the allocated GPU. The generated stream is verified against its recipe. A requeue can replay this short fit from its seed. The retained evaluation checkpoint has the lowest exact population KL among the scheduled evaluations, including initialization.
