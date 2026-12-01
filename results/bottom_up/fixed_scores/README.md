# Can a single head learn the weighting rule when its scores are given?

Opened 2026-11-30. Three distinct colors are assigned to three supplied scores, 0, 1 and 2. One color is then drawn. In the redundant game the drawing weights are 1, 9 and 9. In the independent game they are 1, 3 and 9. Each isolated head predicts the drawn color and learns from that sampled outcome. The colors change assignments across examples. [Study and launch instructions](../../../experiments/bottom_up/README.md)

## Findings

The polynomial learned both rules from sampled next colors. The exponential learned the independent rule and converged close to its best mathematically possible fit on the redundant rule. Each head saw the same 128,000 sampled colors as its counterpart within each rule and seed. These are terminal measurements averaged over three seeds, with the weight at score zero set to one.

| Target weights | Exponential weights | Polynomial weights | Exponential KL (nats) | Polynomial KL (nats) |
| --- | --- | --- | ---: | ---: |
| 1, 9, 9 | 1, 1.972, 3.887 | 1, 9.052, 8.955 | 0.098007 | 0.000174 |
| 1, 3, 9 | 1, 3.006, 9.034 | 1, 3.000, 9.047 | 0.000004 | 0.000049 |

For the 1, 9, 9 rule, all three polynomial runs first came within 10% of both target weights between 9,600 and 10,880 examples. Later updates moved the fits in and out of that range. The final stretches within tolerance began at 101,760, 103,040 and 118,400 examples. The exponential never reached the range. Its average terminal KL was within 0.000007 nats of its theoretical minimum.

For the 1, 3, 9 rule, all six runs came within tolerance by 1,280 examples, helped by starting weights already near this target. The median start of the final stretch within tolerance was 53,120 examples for the exponential and 87,040 for the polynomial. [Per-seed measurements](summary.csv)

## Measurements

The exponential head learns one score multiplier. The degree-four polynomial head learns its static sum-of-squares factors from Taylor initialization. Each head's three weights are divided by their sum to give the next-color probabilities. Dividing by the score-zero weight instead makes the learned weights directly comparable with the target patterns above. The colors are distinct, and the mapping from weights to predictions has no trainable parameters.

We compare the terminal weights at scores 1 and 2, relative to score 0, and the exact population KL in nats. At every logged step, including initialization, we compare the predicted distribution over the three colors with the known distribution. KL equals zero at the target. The targets are used for evaluation and for drawing each example's answer. The optimizer receives the sampled answer.

For each seed, we record the earliest logged sample count at which **both** relative weights are within 10% of their respective targets and remain there through every later logged step, with at least five logged evaluations in that final stretch. A second column records the first visit to that range, however brief. Measurements are 640 examples apart. A run missing the cutoff has an empty sample count. The aggregate shows the number reached and the median and range among those that reached it. Non-completions also appear by status in the per-seed table. These counts depend on the optimizer, training length and evaluation cadence. Each of the 2,000 updates uses a batch of 64 sampled colors. [Aggregate table](by_model.csv) · [Pinned run selection](selection.yaml)

![Relative weights at scores one and two over the number of examples presented, for both games.](learned_weights.png)

Lines show the mean weight across completed seeds, and shaded areas span their minimum and maximum. The dashed line shows the target. The dotted line on the redundant game is the exponential head's population optimum. Writing its relative weights as $1,r,r^2$, the optimal $r$ matches the predicted mean score to the true mean score, $27/19$. This gives $r=(4+\sqrt{313})/11\approx1.972$, weights $1,1.972,3.889$ and a minimum KL of 0.09800 nats. In the independent game $r=3$ recovers the drawing distribution exactly.

These samples identify relative weights at three supplied scores. Values of the polynomial between or beyond those scores, and a language model's ability to learn its own queries and keys, are separate questions.

## Regeneration

From the repository root, using the locked Transformer environment, run

```bash
python -m results.bottom_up.fixed_scores.summarize
python -m pytest -q results/bottom_up/fixed_scores/tests
```
