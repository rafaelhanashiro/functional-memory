# Staging

Finished Transformer++ results not yet placed in [results](../results/README.md), the folders that mirror the
results site. Each topic holds what a results folder holds: a README (question, runs, findings, limits, date opened),
a selection pinned by `scaffolds.records refresh`, and any figures with the code and tests that regenerate them, so
placing a topic is a move. The user places topics, in a session together; until then nothing here is on the site.
The suggested homes are starting points for that session, not decisions.

## New results

| Topic | Question | Result | Opened | Suggested home |
| --- | --- | --- | --- | --- |
| [dk4_exp_prefactor_sos](dk4_exp_prefactor_sos/README.md) | At `d_K` 4, does `e^s h_t(z)` (SoS core 16) serve as well as `z h_t(z)` at one, two and four times the recipe's rate? | Yes: 19.101, 18.617 and 18.273, below exp at every rate (−0.47% and −0.27% at the same rate, −1.51% against exp's best) and within 0.5% of `z h_t(z)` (18.203 at four times). | 2026-11-24 | The d_K = 4 page, in Prefactors |
| [dk4_pure_tanh_sos_rates](dk4_pure_tanh_sos_rates/README.md) | At `d_K` 4, do pure tanh SoS factors catch up with affine ones at double and four times the rate, and do they need the raw-input L2? | With the L2 input both prefactors beat exp's best at four times (`e^s h_t(z)` 18.332, −1.19%; `z h_t(z)` 18.470, −0.45%) but trail the affine factors by 0.32% and 1.47%; without it they lose 2.3–3.9%. At double the rate 18.738. | 2026-11-23 | The d_K = 4 page, in Pure tanh coefficients |
| [dk4_static_sos](dk4_static_sos/README.md) | At `d_K` 4, does `z h(z)` with a degree-eight SoS core benefit from query-conditioned factors? | Yes, more than at `d_K` 64: static factors reach 19.680, 1.11% behind query (0.37% at 64). | 2026-11-22 | The d_K = 4 page, beside Parts of SoS + softplus prefactor; or SoS / Softplus with static_sos |
| [exp_prefactor_core_degree](exp_prefactor_core_degree/README.md) | Does `e^s h_t(z)` gain from a degree-twelve SoS core at `d_K` 64? | No: 14.086 and 14.036 at the recipe's and double rate against the degree-eight core's 14.067 and 14.001 (+0.13%, +0.24%); both cores beat exp by 1.2–1.5%. | 2026-11-25 | SoS / Softplus, beside sos_score_prefactors |
| [exp_prefactor_raw_l2](exp_prefactor_raw_l2/README.md) | Does raw-input L2 on the coefficient generator help `e^s h_t(z)` at `d_K` 64? | No: 14.088, 14.050 and 14.188 at one, two and four times the rate against the plain input's 14.067, 14.001 and 14.179 (+0.06–0.35%). | 2026-11-26 | Other: coefficient_input_norm, as its `e^s h_t(z)` part |
| [exp_query_fork](exp_query_fork/README.md) | Does a trained exp model gain from switching to a Taylor-initialized query polynomial when both branches get the same next 7,570 batches? | No: the query branch ends at 13.2044 against exp's 13.1981 (+0.05%), behind at 27 of 28 evaluations. The switch costs +23.64 perplexity at the fork (37.86 against 14.22) and is within 1.1% after 100 updates. | 2026-11-27 | Diagnostics: continued_pretraining |
| [sos_score_prefactors](sos_score_prefactors/README.md) | Is softplus the best prefactor `f(s)` in front of a query SoS core? | exp and softplus tie (14.067–14.097); sigmoid is 0.4–1.2% worse; swish 17% worse and unstable. | 2026-11-20 | SoS / Softplus, beside softplus_sos |
| [softplus_input_prefactors](softplus_input_prefactors/README.md) | Do static coefficients or a factor `z` help the direct polynomial of `z = softplus(s)`? | The factor helps: static `z p(z)` 14.114 and query `z p_t(z)` 14.159 beat exp by 1.00% and 0.69%; static `p(z)` (14.351) does not. | 2026-11-20 | SoS / Softplus, beside softplus_inputs |
| [raw_score_prefactors](raw_score_prefactors/README.md) | Does a prefactor of the raw score help the query polynomial `p_t(s)`? | `e^s p_t(s)` and `softplus(s) p_t(s)` both reach 14.118: 1.43% below the control and 0.98% below exp. | 2026-11-25 | SoS / Softplus, beside softplus_inputs |
| [Polynomial gradient dynamics](polynomial_gradient_dynamics/README.md) | How do the polynomial coefficients and backbone adapt together? | Direct query and static gradient traces are complete. The exp-prefactored sum-of-squares diagnostic reached best PPL 14.0456. Freezing the learned coefficients at step 500 cost 0.01378 PPL at step 2,000 in the matched fork. Removing negative weights changes normalized head outputs by 5.78% with trainable coefficients and 3.11% with frozen coefficients at step 2,000. Five raw query-polynomial runs measure first-token RMSNorm floor counts and coefficient gradients. | 2026-11-26 | Diagnostics / Learning dynamics |
| [static_exp_prefactor_sos](static_exp_prefactor_sos/README.md) | Does static SoS keep the query SoS's lead over exp under exp of the raw score at `d_K` 64? | Yes: with the degree-twelve core 14.091 and 14.038 at the recipe's and double rate, 1.16% and 1.22% below exp at the same rate and tying query (+0.04%, +0.02%); the degree-eight core's 14.141 and 14.053 trail query by 0.53% and 0.37%. | 2026-12-01 | Parametrizations, beside the static SoS comparison |
| [swish](swish/README.md) | Does swish, `s sigmoid(s)`, replace exp as a fixed score function? | No: 18.393, 29% behind exp. | 2026-11-20 | Fixed kernels, beside pointwise_attention |

## Replacements

Reruns that replace a run already placed in `results/`, staged under `replacements/<topic>/` so a changed result is
seen before it is taken in; they are resolved with the user right away. None is waiting.
