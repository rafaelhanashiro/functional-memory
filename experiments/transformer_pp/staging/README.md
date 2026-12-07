# Staging

Finished Transformer++ results not yet placed in [results](../results/README.md), the folders that mirror the
results site. Each topic holds what a results folder holds: a README (question, runs, findings, limits, date opened),
a selection pinned by `scaffolds.records refresh`, and any figures with the code and tests that regenerate them, so
placing a topic is a move. The user places topics, in a session together; until then nothing here is on the site.
The suggested homes are starting points for that session, not decisions.

## New results

| Topic | Question | Result | Opened | Suggested home |
| --- | --- | --- | --- | --- |
| [Degree scaling at m = 12](degree_scaling_m12/README.md) | How do fixed Hermite and learned static do at m = 12, the degree-scaling cells not yet run? | Hermite 14.203 (−0.38% vs exp), the collection's best cell; static 14.246 (−0.08%), a tie; both improve on m = 8, unlike Taylor | 2026-12-07 | [degree scaling](../results/pretraining/polynomial/degree_scaling/README.md), its two not-run cells |
| [Exp input to the query sum of squares](exp_input_sos/README.md) | How does the degree-eight query SoS do on z = e^s, alone and times softplus(s)? | h(e^s) 14.144 (−0.79% vs exp), the best input without a prefactor; softplus(s) h(e^s) 14.203, worse than on the raw score (14.097) | 2026-12-06 | [SoS score prefactors](../results/pretraining/parametrizations/prefactors/sos_score_prefactors/README.md), a z = e^s row group |
| [Polynomial gradient dynamics](polynomial_gradient_dynamics/README.md) | How do the polynomial coefficients and backbone adapt together? | Direct query and static gradient traces are complete. The exp-prefactored sum-of-squares diagnostic reached best PPL 14.0456. Freezing the learned coefficients at step 500 cost 0.01378 PPL at step 2,000 in the matched fork. Removing negative weights changes normalized head outputs by 5.78% with trainable coefficients and 3.11% with frozen coefficients at step 2,000. Five raw query-polynomial runs measure first-token RMSNorm floor counts and coefficient gradients. | 2026-11-26 | Diagnostics / Learning dynamics |

## Replacements

Reruns that replace a run already placed in `results/`, staged under `replacements/<topic>/` so a changed result is
seen before it is taken in; they are resolved with the user right away. None is waiting.
