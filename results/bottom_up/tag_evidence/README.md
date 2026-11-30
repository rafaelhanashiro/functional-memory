# Does the second matching tag change the answer probability?

Opened 2026-11-30. Four language models learn to predict a value token from records tagged neither, A, B or both. On the redundant rule, any matching tag gives a record weight nine. On the independent rule, each match multiplies a record's weight by three. Both rules assign weight one to a record with no match. Each truth distribution is normalized over the four displayed values. Each run uses the full causal next-token loss. [Training recipes and task](../../../experiments/bottom_up/README.md#redundant-and-independent-tag-evidence)

## Findings

Both models learned that a second match is worth more under the independent rule. The exponential baseline came closer to the target double-to-single probability ratio under both rules. It also had lower average next-token KL across A, B and AB queries. Lower KL indicates a more accurate answer distribution and zero is exact.

| Rule | Model | Target double/single on AB | Predicted double/single on AB | AB answer KL (nats) | All-query answer KL (nats) |
| --- | --- | ---: | ---: | ---: | ---: |
| Redundant | Exp + head RMSNorm | 1 | 1.185 | 0.0507 | 0.1019 |
| Redundant | Static poly + head RMSNorm | 1 | 1.216 | 0.0334 | 0.1045 |
| Independent | Exp + head RMSNorm | 3 | 2.618 | 0.0500 | 0.0793 |
| Independent | Static poly + head RMSNorm | 3 | 2.397 | 0.0689 | 0.0882 |

The polynomial's strongest result was on the redundant AB query. Its complete answer distribution was closer to the truth, including a 5.4% mean probability on the unmatched color versus 6.8% for exp and a 3.6% target. Exp did better on each of the two single-tag queries. [Probabilities by query and record](probabilities.csv)

![Mean probability of each record's color when querying both tags. Black lines show the exact targets.](answer_probabilities.png)

All four models placed about 99% of answer probability on the displayed colors. Changing the query from A to B should transfer probability from the A-only color to the B-only color. We average the drop for A-only and the gain for B-only on the same records. On redundant evidence this shift was 21.2 percentage points for exp and 15.2 for the polynomial, against a target of 40. On independent evidence both shifts were within 0.02 points of zero, against a target of 25. On that rule a predictor that knows the four tag/color assignments and always outputs the query-averaged distribution also scored better (0.0607 nats) than either trained model. [All-query measurements](summary.csv)

Resetting only the polynomial coefficients to their initial Taylor values raised all-query KL from 0.105 to 0.260 on redundant evidence and from 0.088 to 0.316 on independent evidence. The learned curves matter to these trained checkpoints. The heads also learned different shapes. For example, in the redundant run the largest weight of layer 0, head 2 was just 1.035 times the smallest across the central 90% score interval plotted below. This interval covers scores against stored colors when querying AB. A head's score can vary even for records with the same number of matches.

![Learned and initial polynomial curves for each layer and head over the scores observed for stored values.](kernel_shapes.png)

All four runs used seed 0. Each tag set had its own token, including AB. Learned embeddings, queries, keys, multiple layers and the vocabulary readout can all encode the task rule. These results measure what the end-to-end models learned in this setting. A comparison with a model trained from scratch with frozen Taylor coefficients would be needed to isolate a training benefit from learning the curve. [Run selection](selection.yaml)

## Evaluation

For each of 4,096 held-out record presentations, query A, B and AB separately. Color assignments for these records are disjoint from training and checkpoint selection. Compare the complete next-token distribution to the known truth using KL divergence in nats. Probability placed on tokens outside the four displayed colors incurs a penalty. The uniform baseline gives each displayed color probability 1/4. The best query-blind baseline sees the tag/color assignments and predicts the mean of the three true query distributions.

The primary shape measurement is the ratio of the mean probability of the double-match record to the mean single-match probability on AB queries. A ratio of 1 under redundant evidence and 3 under independent evidence is correct. In both cases, also inspect the zero-match probability and the full distribution. The score and weight diagnostics use zero-based head and layer indices and the validation-best checkpoints. Each model has three layers and four heads per layer.

An analytic comparison predicts each record directly with weight $r^m$, where $m$ is its raw match count. Across the four possible records, a query with $k$ tags has expected match count $kr/(1+r)$ under this predictor. Matching its mean count to the true mean across the three queries minimizes KL. For redundant evidence the optimum is $r=27/8$, giving average KL 0.09552 nats. For independent evidence $r=3$ gives zero KL. This calculation describes a predictor tied to raw overlap. In the trained LM both the scores and the output mapping are learned.

The head probe records the scaled dot product after RoPE, the kernel weight before head RMSNorm, and the fraction of weight assigned to each key across the nine positions. It checks that the recovered weights reproduce the native weighted sum of values. The polynomial intervention replaces the learned static factors with their initial Taylor factors at evaluation time, keeping all other trained parameters fixed. This measures dependence of that checkpoint on the factors it trained with.

## Regeneration

In the locked Transformer environment, from the repository root:

```bash
python -m results.bottom_up.tag_evidence.summarize
python -m results.bottom_up.tag_evidence.plot
python -m results.bottom_up.tag_evidence.kernel_shapes
```

To regenerate a run's held-out measurements, use its explicitly selected validation-best checkpoint on Kennel in a Slurm allocation:

```bash
JAX_PLATFORMS=cpu python -m results.bottom_up.tag_evidence.probe "experiments/bottom_up/runs/$run_id"
```
