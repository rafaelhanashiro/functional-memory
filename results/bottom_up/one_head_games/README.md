# Can a one-head Transformer++ learn both drawing rules?

Opened 2026-12-02. A causal Transformer with one layer, one head, width 64, 64 query/key and value channels, and a SwiGLU intermediate width of 192 learns to predict a sampled next color. The sequence contains the three colors in a random order, a DRAW token, and the answer. Each rule trains an unnormalized exponential and a static degree-four sum-of-squares polynomial, each with per-head RMSNorm. Q, K, V, the output projection, residual block and vocabulary readout are trained end to end. [Study and training recipe](../../../experiments/bottom_up/README.md)

## Findings from the original twelve runs

With one learned Transformer++ layer and head, **both exp and the polynomial fit the redundant rule**. Across three seeds each, all six models met the convergence criterion between updates 12,800 and 13,600. In the earlier fixed-score experiment, an exponential on scores 0, 1 and 2 could only produce weights proportional to $(1,r,r^2)$. Here the model learns the scores, values and vocabulary readout, and exp reached the target next-color probabilities. [Fixed-score comparison](../fixed_scores/README.md)

Each triplet below gives the terminal probabilities of the first, second and third input colors, averaged equally over all six orders and three seeds. The largest mean probability assigned to DRAW in any of the twelve models was below 0.00002%.

| Drawing weights | True probabilities | Exponential | Static polynomial |
| --- | --- | --- | --- |
| 1, 9, 9 | 5.26%, 47.37%, 47.37% | 5.18%, 47.33%, 47.49% | 5.18%, 47.38%, 47.44% |
| 1, 3, 9 | 7.69%, 23.08%, 69.23% | 7.68%, 23.06%, 69.26% | 7.72%, 23.12%, 69.16% |

For the independent rule, seeds 0 and 2 met the criterion with both kernels. Both seed-1 models reached the original 16,000-update budget. Their terminal worst-case errors were 1.08 percentage points for exp and 0.92 for the polynomial. Reaching the tolerance once was insufficient to stop training, which required five consecutive evaluations. Each model's lowest-KL checkpoint had a worst-case error under one percentage point. The seed-1 repeats below test whether more training changes that outcome. [Per-seed terminal and best measurements](summary.csv)

The attention measurements explain why the fixed-score prediction bound does not apply. Across the six redundant-rule runs, the first color received **45.9–47.4% of the head's kernel weight**, averaged over the six orders within each run, while its final answer probability was only **5.15–5.22%**. DRAW itself received 47.1–51.2% of the head weight. A head can put most of its weight on the least likely color and on DRAW while the full model correctly gives the other two colors equal, high probability. [Head weights and output probabilities](head_weights.csv)

These measurements cover the full population of six three-color prompts, all of which occur during training. They establish a small exponential model's ability to fit these drawing rules with learned representations. Generalization to new colors, longer contexts or natural text remains untested.

## Measurements

Every possible color ordering is evaluated at DRAW. After reordering the next-token probabilities by input position, the targets for the first, second and third colors are proportional to (1, 9, 9) for the redundant rule and (1, 3, 9) for the independent rule. The target probability of DRAW as an answer is zero. Answer KL measures the difference between the true and predicted distributions in nats, averaged over all six orders. Worst probability error is the largest absolute difference for any of the four tokens on any order. Full-sequence validation NLL also covers the predictions leading up to DRAW. [Seed means and ranges](by_model.csv) · [Per-seed results](summary.csv) · [Run selection](selection.yaml)

![Worst next-color probability error over training, by rule, model, and seed.](answer_error.png)

Each curve follows an individual seed through its final evaluation. The dashed line marks one percentage point of worst error. The convergence criterion also requires mean answer KL at most 0.001 nats for five consecutive evaluations during the lower-learning-rate phase, with the earliest stop at update 9,000. The retained checkpoint is the evaluation with the lowest answer KL, choosing the latest in a tie. For both the terminal and validation-best checkpoints, the head measurements report the scaled DRAW query/key scores, the kernel weights before head RMSNorm and the final next-token probabilities. The kernel share divides each key weight by the sum over all four keys, including DRAW, solely to compare the head's weighting across examples. We average the shares over the six orders. The minimum and maximum output probabilities show variation with the color assignment. Each run's head_probe.json retains all six orderings. [Position-level head and output measurements](head_weights.csv)

Scores can vary by position and color; comparing them with kernel weights and output probabilities can reveal how attention and prediction differ. Learned values, the attention output projection, the residual stream and the vocabulary readout all contribute to the final prediction. A residual gap after training measures performance under the selected optimizer and stopping rule. An architectural limitation would require a separate argument.

## Matched repeats

Both longer independent-rule seed-1 runs passed the same five-check convergence test. The polynomial passed at 16,200 updates with a worst error of 0.76 percentage points, and exp passed at 19,400 with a worst error of 0.97 points. Across both training budgets, each model therefore reached the target on both rules in all three seeds.

The repeats began from the same initialization, consumed a byte-identical prefix of 1,024,000 training examples and used the same learning rate at each update. The initial evaluation matched exactly, but both training trajectories diverged by the first check after training started. The original pair ran on Terrier and the repeats on Doodle, both with A6000 GPUs. The dotted lines show the entire repeated training trajectories. The two stopping steps describe these fresh fits.

Using these converged seed-1 endpoints with the original seed-0 and seed-2 endpoints gives average probabilities of 7.72%, 23.03%, 69.25% for exp and 7.68%, 23.13%, 69.18% for the polynomial.

The repeat table compares every evaluation field in the repeated training prefix against the matching original, including both initialization and the original terminal step. The table records exact equality, maximum absolute difference, and agreement within relative tolerance `2^-7` and absolute tolerance `1e-5`. Steps, examples and learning rates must match exactly. [Matched repeats](extensions.csv) · [Extended head measurements](extension_head_weights.csv)

## Regeneration

From the repository root, using the locked Transformer environment:

```bash
python -m results.bottom_up.one_head_games.summarize
python -m pytest -q results/bottom_up/one_head_games/tests
```

After selecting new runs, run `python -m scaffolds.records refresh results/bottom_up/one_head_games` followed by `python -m results.bottom_up.one_head_games.summarize --pin-probes` to record hashes for the selected head diagnostics.
