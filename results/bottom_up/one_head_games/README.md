# Can a one-head Transformer++ learn both drawing rules?

Opened 2026-12-02. A causal Transformer with one layer, one head, width 64, 64 query/key and value channels, and a SwiGLU intermediate width of 192 learns to predict a sampled next color. The sequence contains the three colors in a random order, a DRAW token, and the answer. Each rule trains an unnormalized exponential and a static degree-four sum-of-squares polynomial, each with per-head RMSNorm. Q, K, V, the output projection, residual block and vocabulary readout are trained end to end. [Study and training recipe](../../../experiments/bottom_up/README.md)

## Measurements

Every possible color ordering is evaluated at DRAW. After reordering the next-token probabilities by input position, the targets for the first, second and third colors are proportional to (1, 9, 9) for the redundant rule and (1, 3, 9) for the independent rule. The target probability of DRAW as an answer is zero. Answer KL measures the difference between the true and predicted distributions in nats, averaged over all six orders. Worst probability error is the largest absolute difference for any of the four tokens on any order. Full-sequence validation NLL also covers the predictions leading up to DRAW. [Seed means and ranges](by_model.csv) · [Per-seed results](summary.csv) · [Run selection](selection.yaml)

![Worst next-color probability error over training, by rule, model, and seed.](answer_error.png)

Each curve follows an individual seed through its final evaluation. The dashed line marks one percentage point of worst error. The convergence criterion also requires mean answer KL at most 0.001 nats for five consecutive evaluations during the lower-learning-rate phase, with the earliest stop at update 9,000. The retained checkpoint is the evaluation with the lowest answer KL, choosing the latest in a tie. For both the terminal and validation-best checkpoints, the head measurements report the scaled DRAW query/key scores, the kernel weights before head RMSNorm and the final next-token probabilities. The kernel share divides each key weight by the sum over all four keys, including DRAW, solely to compare the head's weighting across examples. We average the shares over the six orders. The minimum and maximum output probabilities show variation with the color assignment. Each run's head_probe.json retains all six orderings. [Position-level head and output measurements](head_weights.csv)

Scores can vary by position and color; comparing them with kernel weights and output probabilities can reveal how attention and prediction differ. Learned values, the attention output projection, the residual stream and the vocabulary readout all contribute to the final prediction. A residual gap after training measures performance under the selected optimizer and stopping rule. An architectural limitation would require a separate argument.

## Matched repeats

The independent-rule seed-1 repeats use a longer stream. Their separate table compares every evaluation field in the repeated training prefix against the matching original, including both initialization and the original terminal step. The table records exact equality, maximum absolute difference, and agreement within relative tolerance `2^-7` and absolute tolerance `1e-5`. Steps, examples and learning rates must match exactly. Dotted curves with endpoint markers show the extra evaluations when the prefixes agree within tolerance. [Matched repeats](extensions.csv) · [Extended head measurements](extension_head_weights.csv)

## Regeneration

From the repository root, using the locked Transformer environment:

```bash
python -m results.bottom_up.one_head_games.summarize
python -m pytest -q results/bottom_up/one_head_games/tests
```

After selecting new runs, run `python -m scaffolds.records refresh results/bottom_up/one_head_games` followed by `python -m results.bottom_up.one_head_games.summarize --pin-probes` to record hashes for the selected head diagnostics.
