# Staging

Finished Transformer++ results not yet placed in [results](../results/README.md), the folders that mirror the
results site. Each topic holds what a results folder holds: a README (question, runs, findings, limits, date opened),
a selection pinned by `scaffolds.records refresh`, and any figures with the code and tests that regenerate them, so
placing a topic is a move. The user places topics, in a session together; until then nothing here is on the site.
The suggested homes are starting points for that session, not decisions.

## New results

| Topic | Question | Result | Opened | Suggested home |
| --- | --- | --- | --- | --- |
| [plain_qk](plain_qk/README.md) | At `d_K` 64, is QK normalization a good idea: how do exp, static and query `m` = 8 and `e^s h_t(z)` fare on plain scaled dot-product scores, at one and two times the rate? | Yes: without it every kernel that trained loses 4.1–4.7% at the recipe's rate (exp 5.3% at double), and exp, static and query tie within 0.14%; `e^s h_t(z)` overflowed FP32 on Mosaic during warmup at both rates (updates 273 and 265). | 2026-12-06 | Other: a new qk_normalization folder; or Polynomial / d_K scaling, beside learning_rate |
| [Polynomial gradient dynamics](polynomial_gradient_dynamics/README.md) | How do the polynomial coefficients and backbone adapt together? | Direct query and static gradient traces are complete. The exp-prefactored sum-of-squares diagnostic reached best PPL 14.0456. Freezing the learned coefficients at step 500 cost 0.01378 PPL at step 2,000 in the matched fork. Removing negative weights changes normalized head outputs by 5.78% with trainable coefficients and 3.11% with frozen coefficients at step 2,000. Five raw query-polynomial runs measure first-token RMSNorm floor counts and coefficient gradients. | 2026-11-26 | Diagnostics / Learning dynamics |

## Replacements

Reruns that replace a run already placed in `results/`, staged under `replacements/<topic>/` so a changed result is
seen before it is taken in; they are resolved with the user right away. None is waiting.
