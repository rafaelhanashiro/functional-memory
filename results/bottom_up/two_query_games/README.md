# Can one head switch drawing rules when the query changes?

Opened 2026-12-02. A one-layer, one-head Transformer++ sees the same three colors in a shuffled order. A fourth token, either DRAW_A or DRAW_B, selects the distribution that generates the next color. Every training run sees both queries. We compare unnormalized exponential attention and a learned static degree-four sum-of-squares polynomial, both with per-head RMSNorm. The models train on sampled next tokens at all four transitions. [Study and launch commands](../../../experiments/bottom_up/README.md) · [Selected runs](selection.yaml)

## Reading the comparison

For a prefix such as red, blue, green, switching only the fourth token from DRAW_A to DRAW_B should lower the probability of blue by 24.29 percentage points and raise the probability of green by 21.86. We measure the switch for each of the six color orderings in each seed. Each point in the figure represents one ordering and seed at its terminal checkpoint. Horizontal black lines give the target change. A model that ignores the query would land at zero for every color.

![Change in the predicted probability of each color position when switching from DRAW_A to DRAW_B.](cue_switch.png)

| Input | First color | Second color | Third color |
| --- | ---: | ---: | ---: |
| DRAW_A, target probability | 5.26% | 47.37% | 47.37% |
| DRAW_B, target probability | 7.69% | 23.08% | 69.23% |
| Difference, B minus A | +2.43 points | −24.29 points | +21.86 points |

Both queries are equally likely for each ordering. A predictor ignoring the query minimizes expected answer cross-entropy by returning the average of their probability vectors. Its mean answer KL divergence is 0.03283 nats, and its worst probability error is 12.15 percentage points. This worst-case lower bound follows from the gap between the second color's two target probabilities. The midpoint attains it.

The exact population evaluation covers all 12 prompts, including the probability assigned to either query token as an answer. Fitting these prompts establishes that the model can use the query in this game. Every ordering and token identity is present during training. A lookup table indexed by query and slot could solve both rules. Within the Transformer++, the query can act through the attention weights or through its own residual embedding and the SwiGLU network. Positionwise changes in the head's weight shares describe what the trained head does on these prompts.

## Measurements and regeneration

The [run summary](summary.csv) gives terminal and lowest-mean-answer-KL checkpoints separately. The [per-rule table](by_rule.csv) gives exact mean answer KL, worst probability error, answer probabilities by input position, and head weight shares. Each share divides the pre-RMS kernel weight by its sum over the three color keys and the current query, then averages over the six orders. The [paired query changes](cue_switch.csv) report B minus A by color and query position for each order. Probability fields and their differences are expressed as fractions. The run summary's mean head share distance is half the sum of the absolute changes in shares, averaged over orders.

From the repository root, in the locked Transformer environment:

```bash
python -m results.bottom_up.two_query_games.summary
python -m pytest -q results/bottom_up/two_query_games/tests
```

After updating the run selection, use `python -m scaffolds.records refresh results/bottom_up/two_query_games` followed by `python -m results.bottom_up.two_query_games.summary --pin-probes` to refresh the scientific inputs and head-probe hashes.
