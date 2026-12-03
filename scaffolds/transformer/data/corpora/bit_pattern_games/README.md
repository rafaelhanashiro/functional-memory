# Bit-pattern color games

Each row contains three record tokens, a query token and a sampled answer color. A record token encodes its color and four-bit key as `16 * color + key`. Query tokens are `48 + query` and answer colors are `64 + color`. The vocabulary has 67 entries. Each prompt displays all three colors exactly once and three distinct keys.

For a key matching the query in $m$ of its four bit positions, the extremes rule gives weight $1+2(m-2)^2$. The monotone rule gives weight $3^{m/2}$. The probability of an answer color is its weight divided by the sum of the three displayed weights. Both games have weights from one to nine.

## Training and evaluation

The 16 queries each have four held-out keys; each key is held out for four queries. The split holds out exactly one quarter of the query–key pairs in each match-count stratum, giving counts 4, 16, 24, 16 and 4 for $m=0,1,2,3,4$. For query $q$, the four keys are $M(q)$ XOR each of 0, 15, 3 and 1, where $M$ multiplies by $x$ modulo $x^4+x+1$. Both $M$ and $q\mapsto q\mathbin{\mathrm{XOR}}M(q)$ permute the 16 four-bit vectors.

A training sample chooses a query uniformly, then an ordered triple of distinct keys uniformly from its twelve training keys, and an independent uniform permutation of the three colors. The next color is drawn from the known probabilities. Each rule and seed (0, 1, 2) has a stream of 2,048,000 rows, sufficient for 32,000 batches of 64. Independent PCG64 streams generate the query, key triple, color permutation and sampling uniform. Their seeds are shared across rules so both games receive identical prompts and use the same uniform for the answer draw.

Evaluation contains 2,304 seen-pair prompts followed by 2,304 held-out prompts. Each group covers 16 queries, 24 ordered triples from a four-key block, and six color assignments per ordered triple. The held-out block exhausts the allowed test keys. The seen block applies XOR with 4 to each of the four held-out keys and provides a balanced subset of training support. The two blocks are disjoint for every query. This translation preserves the distribution of entire match-count triples over the 16 queries; each exact target answer distribution therefore occurs equally often in both evaluation groups. Each group contains 72 prompts with an exact, opposite and half-matching key together and 432 uniform-target prompts under the extremes rule. The packed evaluation shard includes a sampled final color for format compatibility. Evaluation computes the exact probabilities from the first four tokens.

## Reconstruction

From the repository root, use its locked Transformer environment.

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.transformer.data.corpora.bit_pattern_games.build "$HOME/datasets/bit_pattern_games_v1"
```

The builder compares every new manifest and shard against the committed checksums and verifies existing shards against their reconstruction. [Construction record](construction.json)
