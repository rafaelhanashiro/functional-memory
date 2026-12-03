# Staging

Finished Transformer++ results not yet placed in [results](../results/README.md), the folders that mirror the
results site. Each topic holds what a results folder holds: a README (question, runs, findings, limits, date opened),
a selection pinned by `scaffolds.records refresh`, and any figures with the code and tests that regenerate them, so
placing a topic is a move. The user places topics, in a session together; until then nothing here is on the site.
The suggested homes are starting points for that session, not decisions.

## New results

| Topic | Question | Result | Opened | Suggested home |
| --- | --- | --- | --- | --- |
| [exp_prefactor_core_degree](exp_prefactor_core_degree/README.md) | Does `e^s h_t(z)` gain from a degree-twelve SoS core at `d_K` 64? | No: 14.086 and 14.036 at the recipe's and double rate against the degree-eight core's 14.067 and 14.001 (+0.13%, +0.24%); both cores beat exp by 1.2–1.5%. | 2026-11-25 | SoS / Softplus, beside sos_score_prefactors |
| [exp_prefactor_raw_l2](exp_prefactor_raw_l2/README.md) | Does raw-input L2 on the coefficient generator help `e^s h_t(z)` at `d_K` 64? | No: 14.088, 14.050 and 14.188 at one, two and four times the rate against the plain input's 14.067, 14.001 and 14.179 (+0.06–0.35%). | 2026-11-26 | Other: coefficient_input_norm, as its `e^s h_t(z)` part |
| [exp_query_fork](exp_query_fork/README.md) | Does a trained exp model gain from switching to a Taylor-initialized query polynomial when both branches get the same next 7,570 batches? | No: the query branch ends at 13.2044 against exp's 13.1981 (+0.05%), behind at 27 of 28 evaluations. The switch costs +23.64 perplexity at the fork (37.86 against 14.22) and is within 1.1% after 100 updates. | 2026-11-27 | Diagnostics: continued_pretraining |
| [narrow_exp_prefactors](narrow_exp_prefactors/README.md) | Do the softplus and sigmoid prefactors help the exponential at `d_K` 4? | No: softplus(s) exp(s) is 1.9% behind exp (19.552) and trains unstably; sigmoid(s) exp(s) ties it (19.240). | 2026-11-26 | Fixed kernels: pointwise_attention, beside the exponential with score functions |
| [narrow_key_budget](narrow_key_budget/README.md) | With twice the training tokens, does `z h_t(z)` (SoS core 16) keep its lead over exp at `d_K` 4? | Yes, by less: 16.505 against exp's 16.614 (−0.66%), both at double the rate; at 1x the lead is 2.5%. At four times the rate `z h_t(z)` trains unstably (16.741). | 2026-11-24 | Scalings: token_budget, as its `d_K` 4 part; or beside narrow_keys |
| [narrow_softplus_prefactor_sos](narrow_softplus_prefactor_sos/README.md) | At `d_K` 4, does `softplus(s) h_t(s)` serve as well as `z h_t(z)`? | At four times the rate, yes: 18.541 against 18.569, and 0.68% below exp's best. At the recipe's rate it is 1.9% behind `z h_t(z)` and unstable (19.841). | 2026-11-25 | Beside narrow_keys; or SoS / Softplus with sos_score_prefactors |
| [pure_tanh_prefactors](pure_tanh_prefactors/README.md) | At `d_K` 4, how close to exp do bounded pure tanh coefficients come, alone or under a prefactor, and do they beat the affine generator at `d_K` 64? | None reaches exp (19.190); the closest, `z h_t(z)` with pure tanh square factors, is 19.385 (+1.0%), and `e^s P_t(s)` at degree 16 19.483 (+1.5%). At `d_K` 64 pure tanh trails the affine generator (+1.53% at degree 8, +0.23% at 16) and at degree 16 has more gradient spikes (14 against 5). | 2026-11-22 | Polynomial parametrizations: Activations; the affine degree-16 run at `d_K` 64 also fills a cell of sos/sum_of_squares |
| [sos_score_prefactors](sos_score_prefactors/README.md) | Is softplus the best prefactor `f(s)` in front of a query SoS core? | exp and softplus tie (14.067–14.097); sigmoid is 0.4–1.2% worse; swish 17% worse and unstable. | 2026-11-20 | SoS / Softplus, beside softplus_sos |
| [softplus_input_prefactors](softplus_input_prefactors/README.md) | Do static coefficients or a factor `z` help the direct polynomial of `z = softplus(s)`? | The factor helps: static `z p(z)` 14.114 and query `z p_t(z)` 14.159 beat exp by 1.00% and 0.69%; static `p(z)` (14.351) does not. | 2026-11-20 | SoS / Softplus, beside softplus_inputs |
| [raw_score_prefactors](raw_score_prefactors/README.md) | Does a prefactor of the raw score help the query polynomial `p_t(s)`? | `e^s p_t(s)` and `softplus(s) p_t(s)` both reach 14.118: 1.43% below the control and 0.98% below exp. | 2026-11-25 | SoS / Softplus, beside softplus_inputs |
| [Polynomial gradient dynamics](polynomial_gradient_dynamics/README.md) | How do the polynomial coefficients and backbone adapt together? | Direct query and static gradient traces are complete. The exp-prefactored sum-of-squares diagnostic reached best PPL 14.0456. Freezing the learned coefficients at step 500 cost 0.01378 PPL at step 2,000 in the matched fork. Removing negative weights changes normalized head outputs by 5.78% with trainable coefficients and 3.11% with frozen coefficients at step 2,000. Five raw query-polynomial runs measure first-token RMSNorm floor counts and coefficient gradients. | 2026-11-26 | Diagnostics / Learning dynamics |
| [static_exp_prefactor_sos](static_exp_prefactor_sos/README.md) | Does static SoS keep the query SoS's lead over exp under exp of the raw score at `d_K` 64? | Yes: with the degree-twelve core 14.091 and 14.038 at the recipe's and double rate, 1.16% and 1.22% below exp at the same rate and tying query (+0.04%, +0.02%); the degree-eight core's 14.141 and 14.053 trail query by 0.53% and 0.37%. | 2026-12-01 | Parametrizations, beside the static SoS comparison |
| [swish](swish/README.md) | Does swish, `s sigmoid(s)`, replace exp as a fixed score function? | No: 18.393, 29% behind exp. | 2026-11-20 | Fixed kernels, beside pointwise_attention |

## Replacements

Reruns that replace a run already placed in `results/`, staged under `replacements/<topic>/` so a changed result is
seen before it is taken in; they are resolved with the user right away. None is waiting.
