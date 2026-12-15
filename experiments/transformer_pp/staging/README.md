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
| [Query-dependent temperature](query_temperature/README.md) | Does a query-dependent temperature, QK RMSNorm's cosine per-token query scale, help degree-eight polynomial attention at Q/K width 64? | Where both sides trained it moved validation perplexity by at most 0.49%, either way: it helped static `h(z)` 0.49% (14.057 against a Kennel control's 14.126), query direct 0.35% and query `h_t(z)` 0.07%, and cost static direct 0.11% and query `e^s h_t(z)` 0.14%, all on one seed. For exp started at 2, neither the cosine nor the tanh readout helped (+0.06%, +0.03%). Static `e^s h(z)` at double the rate failed numerically at update 3,962 (cause open). | 2026-12-07 | Pretraining / Reference Polynomial / a new Temperature subpage, with [head_scale](head_scale/README.md) |
| [Starting head scale](head_scale/README.md) | Does starting QK RMSNorm's learned per-head score scale above 1, a lower starting temperature, help exp and degree-eight sum-of-squares attention at Q/K width 64? | Exp gained 1.01% started at 2 (14.068 against 14.212), 0.43% at 3, and lost 0.15% at 4. No polynomial gained: the exp-prefactor kernels lost 0.42–1.24%, the softplus-prefactor ones tied, all on one seed. | 2026-12-07 | Pretraining / Reference Polynomial / a new Temperature subpage, with [query_temperature](query_temperature/README.md) |

## Replacements

Reruns that replace a run already placed in `results/`, staged under `replacements/<topic>/` so a changed result is
seen before it is taken in; they are resolved with the user right away. None is waiting.
