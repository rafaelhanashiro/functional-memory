# Coefficient optimization

Opened 2026-12-14. Does updating polynomial coefficients four times per backbone
update improve validation perplexity? Does tuning the coefficient learning rate
change the answer?

## Runs

The [selection](selection.yaml) names 23 Transformer++ runs and three one-update
controls. All use degree eight, Q/K width 64, the 15-layer width-896 shape and
seed 42. The controls are Static (`r9c69dd7cfc8d`), Query (`r25fffc16c2f3`) and
query-dependent sum of squares with softplus inputs and an exponential prefactor
(SoS, `r39d0469cc122`).

Split uses four groups of 64 sequences. Repeat uses the same 256 sequences four
times. Both update the coefficients after each pass and take one backbone step
using the mean of the four backbone gradients. The six original runs use the
backbone learning rate for each coefficient update. We also tested six rate
combinations for standard Query and eleven settings for Split across the three models.

## Findings

At the original rates, neither Split nor Repeat improved validation-best PPL
for any model. Query showed the largest setback, from 14.3228 to 14.6569
with Split and 14.7722 with Repeat. The [replays at updates 598 and 603](../query_split_spikes/README.md)
examine two sharp increases in validation loss during Query Split.

All runs reached their best validation PPL at update 7,500. Parentheses give
terminal PPL at update 7,570.

- **Static** reached 14.2516 (14.2577) with Split at 0.125× the backbone rate,
  compared with 14.2942 (14.2985) for its control.
- **Query** reached 14.2635 (14.2669) with one update at 0.5× for amplitudes
  and offsets and 1× for the projection. The best Split setting reached
  14.3104 (14.3151) at 0.125× and 0.5× respectively.
- **SoS** reached 14.0154 (14.0213) with the best Split setting, compared
  with 14.0014 (14.0088) for its control.

## Limits

These are single-seed results. Would a smaller rate alone account for the
Static improvement? Only Query had a one-update sweep. Split and Repeat clip
coefficient and backbone gradients separately. The tuned Split runs also match
the control's total projection weight decay per batch for Query and SoS.
The original runs applied the full projection decay four times per batch.
