# Does polynomial attention learn the rule for both extremes of bit agreement?

Opened 2026-12-02. Three colored records each carry a four-bit key. A four-bit query determines how likely the red, blue or green record is to supply the next color. Both rules use the number of bits a key shares with the query. The extremes rule gives high weight to both identical and opposite keys. The monotone control gives more weight with each additional match. One one-layer, one-head Transformer++ trains on sampled next tokens for each rule, mechanism and seed. [Training recipe](../../../experiments/bottom_up/README.md) · [Run selection](selection.yaml)

| Matching bits | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both extremes | 9 | 3 | 1 | 3 | 9 |
| Monotone | 1 | √3 | 3 | 3√3 | 9 |

With bits encoded as ±1, the dot product of two patterns is $s=2m-4$, where $m$ is the match count. The extremes weights are exactly $1+s^2/2$ and the monotone weights are $3\exp[(\log 3)s/4]$. These curves give the two shapes a direct interpretation. The model learns Q, K, V, its input embeddings and its vocabulary readout. Its internal score can differ from $s$.

## Evaluation

For each query, four of the sixteen keys are held out. Training prompts draw three distinct keys from the other twelve. Held-out prompts contain three unseen query–key pairs. Both the training-support and held-out evaluations use 2,304 prompts, balanced across record order and color assignment. The training-support evaluation matches the held-out distribution of agreement counts. Both splits contain the same individual key and query patterns. Only their combinations differ. [Corpus construction and split](../../../scaffolds/transformer/data/corpora/bit_pattern_games/README.md)

Answer KL is the exact mean divergence from the drawing rule in nats per answer. It uses the target's probability for each color and the model's probabilities from the full vocabulary. Probability on other tokens counts against the model. A predictor always giving each color probability 1/3 defines the uniform-color baseline. Dividing the model's KL by this baseline and subtracting from one gives the fraction of the uniform prediction error removed. [Measurements by run and checkpoint](summary.csv)

Every model receives the same 32,000-update budget. The terminal evaluation is the primary comparison. The validation-best checkpoint minimizes KL on the training-support prompts and breaks ties in favor of the later update. The positive direction for the paired difference is exponential KL minus polynomial KL, so positive differences favor the polynomial. Pairs share a seed and sampled training examples. [Paired comparisons](paired.csv)

![Answer KL of each seed for each rule on seen and held-out query–key pairs.](answer_kl.png)

For the motivating example we also report the average probabilities on prompts containing one opposite key, one two-bit match, and one exact match. In that order, the target probabilities are proportional to (9, 1, 9) for both extremes and (1, 3, 9) for the monotone rule. Each split contains 72 such prompts out of 2,304.

Segments join the exponential and polynomial runs with the same seed. The dashed reference predicts each color with probability 1/3.

## Regeneration

From the repository root, using the locked Transformer environment, run

```bash
python -m results.bottom_up.bit_pattern_games.summary
python -m pytest -q results/bottom_up/bit_pattern_games/tests
```

After changing the run membership, refresh its scientific input hashes with `python -m scaffolds.records refresh results/bottom_up/bit_pattern_games`.
