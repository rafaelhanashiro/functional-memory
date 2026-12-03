# Two-query color games

Each five-token sequence contains the three color tokens in uniformly random order, a query chosen with equal probability, and one sampled answer color. Color IDs are 0, 1 and 2. DRAW_A (ID 3) assigns probabilities 1/19, 9/19 and 9/19 to the first, second and third colors. DRAW_B (ID 4) assigns 1/13, 3/13 and 9/13. The answer is always one of the three colors. The paired models for each seed see the same stream, including the sampled answers.

Each of the three training streams holds 3,072,000 rows, or 48,000 batches of 64. Separate NumPy PCG64 streams sample the ordering, query and answer. The answer draw is a uniform integer from 0 through 246, mapped to positions using the query's exact probabilities. The evaluation split enumerates every ordering and query with 247 rows each, using exact answer frequencies. All twelve prompts have equal probability in the resulting 2,964-row evaluation population.

Two longer streams, `seed_1/train_96000` and `seed_2/train_96000`, each contain 6,144,000 rows. The builder verifies each full 3,072,000-row prefix against the corresponding original training shard.

From the repository root in its locked Transformer environment, run

```bash
python -m scaffolds.transformer.data.corpora.two_query_games.build "$HOME/datasets/two_query_games_v1"
```

The builder checks each generated manifest and shard checksum against the committed references. An existing split is checked against the fresh reconstruction. [Construction record](construction.json)
