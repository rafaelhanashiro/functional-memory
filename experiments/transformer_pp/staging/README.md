# Staging

Finished Transformer++ results not yet placed in [results](../results/README.md), the folders that mirror the
results site. Each topic holds what a results folder holds: a README (question, runs, findings, limits, date opened),
a selection pinned by `scaffolds.records refresh`, and any figures with the code and tests that regenerate them, so
placing a topic is a move. The user places topics, in a session together; until then nothing here is on the site.
The suggested homes are starting points for that session, not decisions.

## New results

| Topic | Question | Result | Opened | Suggested home |
| --- | --- | --- | --- | --- |
| [Polynomial gradient dynamics](polynomial_gradient_dynamics/README.md) | How do the polynomial coefficients and backbone adapt together? | Direct query and static gradient traces are complete. The exp-prefactored sum-of-squares diagnostic reached best PPL 14.0456. Freezing the learned coefficients at step 500 cost 0.01378 PPL at step 2,000 in the matched fork. Removing negative weights changes normalized head outputs by 5.78% with trainable coefficients and 3.11% with frozen coefficients at step 2,000. Five raw query-polynomial runs measure first-token RMSNorm floor counts and coefficient gradients. | 2026-11-26 | Diagnostics / Learning dynamics |
| [Plain-score follow-ups](plain_qk_followups/README.md) | Does `e^s h_t(z)` train on plain scores on the overflow-safe row-power kernel, and how does static m = 8 with QK norm fare at double the rate? | At the recipe's rate `e^s h_t(z)` reached 14.372, the best plain kernel (3.6–3.7% ahead of the other three) and 2.17% behind QK norm; at double it failed numerically at update 1,761 (its gradient's norm overflowed FP32; cause open). Static with QK norm at double reached 14.573, 1.95% behind its rate at 1x. | 2026-12-07 | Pretraining / Polynomial / QK norm / Plain QK |
| [Coefficient optimization](coefficient_optimization/README.md) | Do four coefficient updates per backbone step help? | At the original rates no model improved. After tuning, Static Split reached 14.2516 best PPL versus 14.2942 for its control. Query and SoS did best with one update. | 2026-12-14 | Diagnostics / Learning dynamics |
| [Split query near update 598](query_split_spikes/README.md) | Why did four coefficient updates lose their early advantage? | The coefficient updates helped immediately at 598 and 603. In both cases a first-token gradient drove a damaging backbone update. | 2026-12-15 | Diagnostics / Learning dynamics |

## Replacements

Reruns that replace a run already placed in `results/`, staged under `replacements/<topic>/` so a changed result is
seen before it is taken in; they are resolved with the user right away. None is waiting.
