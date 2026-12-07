# Can one head switch drawing rules when the query changes?

Opened 2026-12-02. A one-layer, one-head Transformer++ sees the same three colors in a shuffled order. A fourth token, either DRAW_A or DRAW_B, selects the distribution that generates the next color. Every training run sees both queries. We compare unnormalized exponential attention and a learned static degree-four sum-of-squares polynomial, both with per-head RMSNorm. The models train on sampled next tokens at all four transitions. [Study and launch commands](../../../experiments/bottom_up/README.md) · [Selected runs](selection.yaml)

## Findings from the six original runs

Both attention mechanisms changed their predictions when the query token changed, with the correct direction on each of the six color orderings in every seed. The table gives terminal probabilities averaged equally over orders and seeds. A model ignoring the query would predict the same probabilities on both rows.

| Input | Target, first / second / third | Exponential | Static polynomial |
| --- | --- | --- | --- |
| DRAW_A | 5.26% / 47.37% / 47.37% | 5.19% / 47.34% / 47.46% | 5.15% / 47.34% / 47.50% |
| DRAW_B | 7.69% / 23.08% / 69.23% | 7.67% / 23.12% / 69.20% | 7.69% / 23.10% / 69.20% |

The required decrease for the second color is 24.29 percentage points. The 36 paired switches across seeds, orderings and mechanisms decreased that probability by 23.16–25.10 points. At their terminal checkpoints, all six runs had mean answer KL below 0.00019 nats. Four met the stricter five-check convergence criterion within 48,000 updates. Exp seed 2 and polynomial seed 1 used the full budget, with terminal worst-case probability errors of 0.79 and 1.20 percentage points respectively. At the lowest-KL checkpoints for those same runs, the worst errors were 0.64 and 0.72 points. [Run summary](summary.csv) · [Individual cue switches](cue_switch.csv)

The second color's head weight moved in the opposite direction from its answer probability. Switching from DRAW_A to DRAW_B raised its average share of kernel weight from 3.87% to 23.89% for exp and from 1.27% to 24.57% for the polynomial. The second-slot share rose on every one of the 36 paired switches, by 19.20–25.92 percentage points. The downstream predictions combine the selected values, residual stream and vocabulary readout. [Per-rule predictions and head-weight measurements](by_rule.csv)

## Reading the comparison

For a prefix such as red, blue, green, switching only the fourth token from DRAW_A to DRAW_B should lower the probability of blue by 24.29 percentage points and raise the probability of green by 21.86. We measure the switch for each of the six color orderings in each seed. Each point in the figure represents one ordering and seed at its terminal checkpoint. Horizontal black lines give the target change. A model that ignores the query would land at zero for every color.

![Change in the predicted probability of each color position when switching from DRAW_A to DRAW_B.](cue_switch.png)

| Input | First color | Second color | Third color |
| --- | ---: | ---: | ---: |
| DRAW_A, target probability | 5.26% | 47.37% | 47.37% |
| DRAW_B, target probability | 7.69% | 23.08% | 69.23% |
| Difference, B minus A | +2.43 points | −24.29 points | +21.86 points |

Both queries are equally likely for each ordering. A predictor ignoring the query minimizes expected answer cross-entropy by returning the average of their probability vectors. Its mean answer KL divergence is 0.03283 nats, and its worst probability error is 12.15 percentage points. This worst-case lower bound follows from the gap between the second color's two target probabilities. The midpoint attains it.

The exact population evaluation covers all 12 prompts, including the probability assigned to either query token as an answer. The convergence test requires mean answer KL of at most 0.001 nats for each rule and all twelve prompts within 0.01 absolute probability error on every token. These conditions must hold at five consecutive evaluations, 200 updates apart, in the lower-rate phase. Fitting these prompts establishes that the model can use the query in this game. Every ordering and token identity is present during training. A lookup table indexed by query and slot could solve both rules. Within the Transformer++, the query can act through the attention weights or through its own residual embedding and the SwiGLU network. Positionwise changes in the head's weight shares describe what the trained head does on these prompts.

## Matched longer runs

Both repeats passed the original five-check criterion. Polynomial seed 1 passed at 43,800 updates, before the learning-rate change, with a worst probability error of 0.71 percentage points. Exponential seed 2 passed at 48,800 updates, with a worst error of 0.78 points. Thus both architectures achieved sustained calibration in all three seeds across the original runs and these fresh fits. Using the four original passing checkpoints and these two repeat endpoints, the second color's mean probability changed from 47.31% to 23.13% with exp and from 47.31% to 23.11% with the polynomial.

We selected the two models that reached the first budget for fresh training from the same initialization. The 48,000-update prefix of each repeat’s training stream contains the same examples and uses the same learning-rate schedule as its selected original. A repeat that reaches that boundary receives fresh samples and a learning rate of 0.000002, with an upper budget of 96,000 updates. The initial evaluations matched exactly. Training metrics first diverged at update 200 for the polynomial and 800 for exp. The repeats therefore provide fresh fits on matched examples. The [training-prefix checks](extension_prefixes.csv) compare all shared evaluations, including the initialization, through the earlier of the two stopping steps. [Repeat selection](extension_selection.yaml) · [Repeat summary](extended_summary.csv) · [Per-rule repeat results](extended_by_rule.csv) · [Paired switches for repeats](extended_cue_switch.csv)

## Measurements and regeneration

The [run summary](summary.csv) gives terminal and lowest-mean-answer-KL checkpoints separately. The [per-rule table](by_rule.csv) gives exact mean answer KL, worst probability error, answer probabilities by input position, and head weight shares. Each share divides the pre-RMS kernel weight by its sum over the three color keys and the current query, then averages over the six orders. The [paired query changes](cue_switch.csv) report B minus A by color and query position for each order. Probability fields and their differences are expressed as fractions. The run summary's mean head share distance is half the sum of the absolute changes in shares, averaged over orders.

From the repository root, in the locked Transformer environment:

```bash
python -m results.bottom_up.two_query_games.summary
python -m pytest -q results/bottom_up/two_query_games/tests
```

After updating the run selection, use `python -m scaffolds.records refresh results/bottom_up/two_query_games` followed by `python -m results.bottom_up.two_query_games.summary --pin-probes` to refresh the scientific inputs and head-probe hashes.
