# Does polynomial attention learn the rule for both extremes of bit agreement?

Opened 2026-12-02. Three colored records each carry a four-bit key. A four-bit query determines how likely the red, blue or green record is to supply the next color. Both rules use the number of bits a key shares with the query. The extremes rule gives high weight to both identical and opposite keys. The monotone control gives more weight with each additional match. One one-layer, one-head Transformer++ trains on sampled next tokens for each rule, mechanism and seed. [Training recipe](../../../experiments/bottom_up/README.md) · [Run selection](selection.yaml)

| Matching bits | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both extremes | 9 | 3 | 1 | 3 | 9 |
| Monotone | 1 | √3 | 3 | 3√3 | 9 |

With bits encoded as ±1, the dot product of two patterns is $s=2m-4$, where $m$ is the match count. The extremes weights are exactly $1+s^2/2$ and the monotone weights are $3\exp[(\log 3)s/4]$. These curves give the two shapes a direct interpretation. The model learns Q, K, V, its input embeddings and its vocabulary readout. Its internal score can differ from $s$.

## Findings

After 32,000 updates neither attention mechanism learned the both-extremes rule on unseen query–key pairs. Every seed scored worse on held-out answer KL than a predictor that always assigns each color probability 1/3. The models also stayed close to uniform-predictor error on the training-support prompts. On the monotone control, exponential attention beat the polynomial in all three matched seeds on both splits.

| Rule | Uniform-color KL | Seen exp | Seen polynomial | Held-out exp | Held-out polynomial |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both extremes | 0.13733 | 0.13315 | 0.13862 | 0.15288 | 0.14731 |
| Monotone | 0.09486 | 0.00829 | 0.05298 | 0.01691 | 0.06805 |

All model entries are terminal means across three seeds in nats. On both extremes the polynomial's mean held-out advantage of 0.00556 nats came from seed 2. Exponential won seeds 0 and 1. On the monotone rule, exp removed 82.2% of the held-out uniform-color error and the polynomial removed 28.3%. At checkpoints chosen by the lowest training-support KL, the estimates gave the same broad result. Both extremes had held-out means of 0.14986 nats for exp and 0.14389 for the polynomial, and the monotone means were 0.01691 and 0.06757. [Per-seed comparisons](paired.csv)

On 72 held-out prompts, each query faced one opposite pattern, one pattern matching in two bits, and one identical pattern. For example, with query `1010`, those relations could be `0101`, `1001`, and `1010`. The table gives the answer probabilities for these relations averaged across the 72 prompts and three seeds.

| Rule | Target, opposite / half / exact | Exponential | Polynomial |
| --- | --- | --- | --- |
| Both extremes | 47.37% / 5.26% / 47.37% | 33.30% / 35.24% / 31.38% | 33.63% / 32.68% / 33.62% |
| Monotone | 7.69% / 23.08% / 69.23% | 11.11% / 21.49% / 67.24% | 23.25% / 26.54% / 50.07% |

The polynomial's weighting function can express the both-extremes curve given the signed bit dot product. These runs show that end-to-end training with sampled answers did not recover that prediction rule at the chosen budget. The experiment leaves open how much of the difficulty comes from learning useful scores versus translating the head output into color probabilities.

## Evaluation

For each query, four of the sixteen keys are held out. Training prompts draw three distinct keys from the other twelve. Held-out prompts contain three unseen query–key pairs. Both the training-support and held-out evaluations use 2,304 prompts, balanced across record order and color assignment. The training-support evaluation matches the held-out distribution of agreement counts. Both splits contain the same individual key and query patterns. Only their combinations differ. [Corpus construction and split](../../../scaffolds/transformer/data/corpora/bit_pattern_games/README.md)

Answer KL is the exact mean divergence from the drawing rule in nats per answer. It uses the target's probability for each color and the model's probabilities from the full vocabulary. Probability on other tokens counts against the model. A predictor always giving each color probability 1/3 defines the uniform-color baseline. Dividing the model's KL by this baseline and subtracting from one gives the fraction of the uniform prediction error removed. [Measurements by run and checkpoint](summary.csv)

Every model receives the same 32,000-update budget. The terminal evaluation is the primary comparison. The validation-best checkpoint minimizes KL on the training-support prompts and breaks ties in favor of the later update. The positive direction for the paired difference is exponential KL minus polynomial KL, so positive differences favor the polynomial. Pairs share a seed and sampled training examples. [Paired comparisons](paired.csv)

![Answer KL of each seed for each rule on seen and held-out query–key pairs.](answer_kl.png)

Segments join the exponential and polynomial runs with the same seed. The dashed reference predicts each color with probability 1/3.

## Regeneration

From the repository root, using the locked Transformer environment, run

```bash
python -m results.bottom_up.bit_pattern_games.summary
python -m pytest -q results/bottom_up/bit_pattern_games/tests
```

After changing the run membership, refresh its scientific input hashes with `python -m scaffolds.records refresh results/bottom_up/bit_pattern_games`.
