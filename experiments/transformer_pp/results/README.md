# Transformer++ results

Results of the [Transformer++ study](../README.md), grouped as on the results site: pretraining
comparisons under `pretraining/`, analyses of trained models and of training under `diagnostics/`.
Each folder has a README (question, runs, findings, limits) and a selection naming its runs, pinned
by `python -m scaffolds.records refresh <folder>`; a folder with figures or tables also holds the
code that regenerates them, with tests. Recipes, measurements, records and retained artifacts stay
under `../runs/`, and one run may serve several folders. Finished results wait in [staging](../staging/README.md) until the user places them. Perplexities are validation-best unless a
README says otherwise.

## Pretraining

### Polynomial

| Folder | Question and findings |
| --- | --- |
| [degree_scaling](pretraining/polynomial/degree_scaling/README.md) | Validation perplexity against degree `m = 1-8` and 12 for fixed Taylor, fixed Hermite, learned static, and query coefficients with projection weight decay, with softmax as the reference level. |
| Learning-rate sweeps: [learning_rate](pretraining/polynomial/learning_rate/README.md) | How does each `d_K` 64 model respond to half to four times the recipe's learning rate? Kernels with an e^s factor prefer 2×, the others 1×; e^s h(z) is best at every rate, 14.001 at 2× against exp's best 14.212 (−1.48%). |
| Coefficient optimization: [query_optimization](pretraining/polynomial/coefficient_optimization/query_optimization/README.md) | Does projection weight decay or 3× learning rate on a, b improve degree-four query attention? At 2.5×, W decay lowers query perplexity by 0.1–0.3% at m = 4 and 8. |
| Coefficient optimization: [coefficient_release](pretraining/polynomial/coefficient_optimization/coefficient_release/README.md) | Do degree-eight learned coefficients held at Taylor through warmup, then released, reach fixed Taylor? None does; query released at update 455 ends 14.229, 0.011 above Taylor. |
| QK Norm: [plain_qk](pretraining/polynomial/qk_norm/plain_qk/README.md) | At `d_K` 64, is QK normalization a good idea: how do exp, static and query `m` = 8 and `e^s h_t(z)` fare on plain scaled dot-product scores, at one and two times the rate? Yes: without it every kernel that trained loses 4.1–4.7% at the recipe's rate (exp 5.3% at double), and exp, static and query tie within 0.14%; `e^s h_t(z)` overflowed FP32 on Mosaic during warmup at both rates (updates 273 and 265). |
| Temperature: [head_scale](pretraining/polynomial/temperature/head_scale/README.md) | At `d_K` 64 and twice the rate, does starting QK RMSNorm's learned per-head score scale above 1, a lower starting temperature, help? Exp gains 1.01% started at 2 (14.068 against 14.212), 0.43% at 3, and loses 0.15% at 4. No degree-eight SoS kernel gains: the exp-prefactor ones lose 0.42–1.24%, the softplus-prefactor ones tie. One seed each. |
| Temperature: [query_temperature](pretraining/polynomial/temperature/query_temperature/README.md) | At `d_K` 64, does a query-dependent temperature, QK RMSNorm's per-token query scale, help? Where both sides trained it moved perplexity by at most 0.49%, either way: static `h(z)` −0.49%, query direct −0.35%, query `h_t(z)` −0.07%, static direct +0.11%, query `e^s h_t(z)` +0.14%, exp started at 2 +0.06% (cosine) and +0.03% (tanh). Static `e^s h(z)` at twice the rate failed numerically at update 3,962. |
| `d_K` scaling: [query_width_degree](pretraining/polynomial/dk_scaling/query_width_degree/README.md) | How do key width `d_K` (8–64) and degree `m` shape decayed-W tanh query coefficients? Width keeps paying at high degree, and the best cell, `d_K` 64 at `m` = 12 (14.226), is slightly below exp (14.257). |
| `d_K` scaling: [narrow_keys](pretraining/polynomial/dk_scaling/narrow_keys/README.md) | How do exp, softmax, `z h_t(z)` and a degree-eight ladder compare as the Q/K width narrows to 16, 8 and 4? exp is best at `d_K` 4 and 0.5% behind `z h_t(z)` at 8 and 16; the raw-score polynomials trail exp by 1.2–6.2%. With a degree-16 core, `z h_t(z)` ties exp at `d_K` 4 (19.192). |
| `d_K` scaling: [learning_rate](pretraining/polynomial/dk_scaling/learning_rate/README.md) | Is the recipe's learning rate the best one at `d_K` 4, 8 and 64? At `d_K` 4 a larger rate helps, the SoS cores most: exp is best at three times (18.553, −3.3%), `z h_t(z)` reaches 18.203 at four times, 1.9% below exp's best. At `d_K` 8 exp improves through six times (15.949, −2.7%) and `z h_t(z)`, 0.54% ahead at the recipe's rate, trails it at every larger one (16.004 at six times, +0.34%), and a degree-sixteen core does no better (15.991 at six times, +0.27%). At `d_K` 64 the recipe's rate is about right: across nine kernels double gains at most 0.5% (best `exp(s) h_t(z)`, 14.001), four times costs the other eight kernels 0.6–1.6%, and the query polynomial loses about 3% at both rates, with gradient spikes. |
| `d_K` = 4: [narrow_softplus_prefactor_sos](pretraining/polynomial/dk_scaling/dk4/narrow_softplus_prefactor_sos/README.md) | At `d_K` 4, does `softplus(s) h_t(s)` serve as well as `z h_t(z)`? At four times the rate, yes: 18.541 against 18.569, level with exp's best (18.553, at three times). At the recipe's rate it is 1.9% behind `z h_t(z)` and unstable (19.841). |
| `d_K` = 4: [narrow_exp_prefactor_sos](pretraining/polynomial/dk_scaling/dk4/narrow_exp_prefactor_sos/README.md) | At `d_K` 4, does `e^s h_t(z)` (SoS core 16) serve as well as `z h_t(z)` at one, two and four times the recipe's rate? Yes: 19.101, 18.617 and 18.273, below exp at every rate (−0.47% and −0.27% at the same rate, −1.51% against exp's best) and within 0.5% of `z h_t(z)` (18.203 at four times). |
| `d_K` = 4: [narrow_static_sos](pretraining/polynomial/dk_scaling/dk4/narrow_static_sos/README.md) | At `d_K` 4, does `z h(z)` with a degree-eight SoS core benefit from query-conditioned factors? Yes, more than at `d_K` 64: static factors reach 19.680, 1.11% behind query (0.37% at 64). |
| `d_K` = 4: [narrow_exp_prefactors](pretraining/polynomial/dk_scaling/dk4/narrow_exp_prefactors/README.md) | Do the softplus and sigmoid prefactors help the exponential at `d_K` 4? No: softplus(s) exp(s) is 1.9% behind exp (19.552) and trains unstably; sigmoid(s) exp(s) ties it (19.240). |
| `d_K` = 4: [pure_tanh_prefactors](pretraining/polynomial/dk_scaling/dk4/pure_tanh_prefactors/README.md) | At `d_K` 4, how close to exp do bounded pure tanh coefficients come, alone or under a prefactor, and do they beat the affine generator at `d_K` 64? None reaches exp (19.190); the closest, `z h_t(z)` with pure tanh square factors, is 19.385 (+1.0%), and `e^s P_t(s)` at degree 16 19.483 (+1.5%). At `d_K` 64 pure tanh trails the affine generator (+1.53% at degree 8, +0.23% at 16) and at degree 16 has more gradient spikes (14 against 5). |
| `d_K` = 4: [pure_tanh_sos_rates](pretraining/polynomial/dk_scaling/dk4/pure_tanh_sos_rates/README.md) | At `d_K` 4, do pure tanh SoS factors catch up with affine ones at double and four times the rate, and do they need the raw-input L2? With the L2 input both prefactors beat exp's best at four times (`e^s h_t(z)` 18.332, −1.19%; `z h_t(z)` 18.470, −0.45%) but trail the affine factors by 0.32% and 1.47%; without it they lose 2.3–3.9%. At double the rate 18.738. |
| `d_K` = 4: [narrow_key_budget](pretraining/polynomial/dk_scaling/dk4/narrow_key_budget/README.md) | With twice the training tokens, does `z h_t(z)` (SoS core 16) keep its lead over exp at `d_K` 4? Yes, by less: 16.505 against exp's 16.614 (−0.66%), both at double the rate; at 1x each one's best rate leaves it 1.9% ahead. At four times the rate `z h_t(z)` trains unstably (16.741). |
| `d_K` = 4: [unscaled_cosine](pretraining/polynomial/dk_scaling/dk4/unscaled_cosine/README.md) | At `d_K` 4, how much do exp and the polynomials depend on the learned score scale? Exp collapses on unscaled cosine scores (35.034, +83%); the query polynomial (23.703) and the softplus-prefactor SoS kernel (23.298) lose 19–20% and beat exp there by 32–34%. |
| `d_K` = 4 · Gated powers: [even_power_gates](pretraining/polynomial/dk_scaling/dk4/gated_powers/even_power_gates/README.md) | At `d_K` 4, can positive mixtures of powers of the score, each under a query-dependent sigmoid gate, with or without a gated exponential, match exp? No: the best, even powers 2–8 plus a gated exponential with Taylor-started gates, trails exp by 2.7% (19.710); the powers alone reach 21.178–24.798, cosine scores cost 13%, and degree 16 or per-order gate rates do not help. |

### Scalings

| Folder | Question and findings |
| --- | --- |
| [l12_d640](pretraining/scalings/l12_d640/README.md) | Every pretraining comparison at the 12-layer width-640 shape, indexed in its README. |
| 12-layer width-640: [shape_pairs](pretraining/scalings/l12_d640/shape_pairs/README.md) | Do the attention-variant comparisons hold at this shape? Eight variants at 1×, each against its reference-shape partner. |
| 12-layer width-640: [budgets](pretraining/scalings/l12_d640/budgets/README.md) | How do the variants compare at 2× and 4× this shape's budget, against exp and their runs at smaller budgets? |
| 12-layer width-640: [softplus_sos](pretraining/scalings/l12_d640/softplus_sos/README.md) | The two degree-twelve softplus–SoS compositions at 1×, 2× and 4×: the prefactor form's lead over exp shrinks from 0.88% to 0.37%, and at 4× it leads raw-score SoS by 0.15%. |
| 12-layer width-640: [score_transforms](pretraining/scalings/l12_d640/score_transforms/README.md) | The degree-eight query polynomial at softplus(s) reaches 17.488 (−0.59% against its control); at the score's absolute value 17.941 (+1.98%). |
| 12-layer width-640: [score_biases](pretraining/scalings/l12_d640/score_biases/README.md) | A signed score shift per polynomial order: static shifts tie (+0.07%), query-dependent shifts lose 3.55%. |
| [token_budget](pretraining/scalings/token_budget/README.md) | Do attention-variant comparisons change between 1× and 2.5× Chinchilla? |
| [context_length](pretraining/scalings/context_length/README.md) | How do the variants compare trained at 4,096 tokens instead of 2,048? |

### FoX / ALiBi

| Folder | Question and findings |
| --- | --- |
| [forget_gate](pretraining/fox_alibi/forget_gate/README.md) | Does a FoX forget gate improve tanh query attention, softmax and exp, and does the original sigmoid gate match Gated DeltaNet's? Per-order cumulative gates beat the shared gate; at m = 8 they reach 13.633, level with FoX exp (13.628). |
| [alibi_decay](pretraining/fox_alibi/alibi_decay/README.md) | Does a constant ALiBi-style decay per head, without RoPE, match the token-dependent forget gate? On softmax (13.899) and exp (13.878) it beats RoPE by 4.4% and 2.7% but trails the forget gate by 1.6% and 1.8%. |
| [query_distance_decay](pretraining/fox_alibi/query_distance_decay/README.md) | Can endpoint dependence, bounded rates, or per-order gates improve query-distance decay? Per-order gates gain 2.2–2.3%; per-order query–key (13.708) beats cumulative FoX by 1.2%. |

### Polynomial parametrizations

| Folder | Question and findings |
| --- | --- |
| Dense: [dense_readout_scale](pretraining/parametrizations/dense/dense_readout_scale/README.md) | Does the dense m = 4 readout need a 1/sqrt(K) scale, and does a pure sigmoid generator beat affine tanh? |
| Activations: [coefficient_forms](pretraining/parametrizations/activations/coefficient_forms/README.md) | Does the query generator's form matter at m = 4? Affine sigmoid (14.756) ties affine tanh (14.774); pure tanh is 53% worse and per-degree pure sigmoid 8–12% worse; none beats fixed Taylor (14.722). |
| Activations: [coefficient_input_norm](pretraining/parametrizations/activations/coefficient_input_norm/README.md) | Does coefficient-input L2 reduce tanh saturation and improve query and SoS perplexity? It improves query m = 8 and regresses SoS m = 8 and both m = 12 forms. |
| Activations: [exp_prefactor_raw_l2](pretraining/parametrizations/activations/exp_prefactor_raw_l2/README.md) | Does raw-input L2 on the coefficient generator help `e^s h_t(z)` at `d_K` 64? No: 14.088, 14.050 and 14.188 at one, two and four times the rate against the plain input's 14.067, 14.001 and 14.179 (+0.06–0.35%). |
| Inputs and prefactors: [sum_of_squares](pretraining/parametrizations/prefactors/sum_of_squares/README.md) | Do nonnegative sum-of-squares query coefficients beat fixed Taylor and exp as the degree grows? 14.196, 14.165 and 14.168 at m = 8, 12 and 16: 0.43–0.65% below exp. |
| Inputs and prefactors: [static_sos](pretraining/parametrizations/prefactors/static_sos/README.md) | Do static SoS coefficients match query-conditioned SoS, with raw scores, softplus inputs, and the softplus prefactor? |
| Inputs and prefactors: [softplus_sos](pretraining/parametrizations/prefactors/softplus_sos/README.md) | Does composing softplus inputs with query SoS help, and should the negative-score tail vanish? The degree-twelve prefactor form reaches 14.093 (−1.15% against exp). |
| Inputs and prefactors: [softplus_inputs](pretraining/parametrizations/prefactors/softplus_inputs/README.md) | Does the query polynomial improve at softplus(s) in place of s? 14.262 at m = 8 (−0.42% against its control, level with exp) and 14.222 at m = 12 (−0.02%). |
| Inputs and prefactors: [softplus_input_prefactors](pretraining/parametrizations/prefactors/softplus_input_prefactors/README.md) | Do static coefficients or a factor `z` help the direct polynomial of `z = softplus(s)`? The factor helps: static `z p(z)` 14.114 and query `z p_t(z)` 14.159 beat exp by 1.00% and 0.69%; static `p(z)` (14.351) does not. |
| Inputs and prefactors: [raw_score_prefactors](pretraining/parametrizations/prefactors/raw_score_prefactors/README.md) | Does a prefactor of the raw score help the query polynomial `p_t(s)`? `e^s p_t(s)` and `softplus(s) p_t(s)` both reach 14.118: 1.43% below the control and 0.98% below exp. |
| Inputs and prefactors: [sos_score_prefactors](pretraining/parametrizations/prefactors/sos_score_prefactors/README.md) | Is softplus the best prefactor `f(s)` in front of a query SoS core? exp and softplus tie (14.067–14.097); sigmoid is 0.4–1.2% worse; swish 17% worse and unstable. |
| Inputs and prefactors: [exp_prefactor_core_degree](pretraining/parametrizations/prefactors/exp_prefactor_core_degree/README.md) | Does `e^s h_t(z)` depend on its SoS core's degree (four, eight or twelve) at `d_K` 64? No: 14.060, 14.067 and 14.086 at the recipe's rate, within 0.2% of one another; at double the rate core twelve trails core eight, 14.036 against 14.001. |
| Inputs and prefactors: [static_exp_prefactor_sos](pretraining/parametrizations/prefactors/static_exp_prefactor_sos/README.md) | Does static SoS keep the query SoS's lead over exp under exp of the raw score at `d_K` 64? Yes: with the degree-twelve core 14.091 and 14.038 at the recipe's and double rate, 1.16% and 1.22% below exp at the same rate and tying query (+0.04%, +0.02%); the degree-eight core's 14.141 and 14.053 trail query by 0.53% and 0.37%. |
| Inputs and prefactors: [exp_input_sos](pretraining/parametrizations/prefactors/exp_input_sos/README.md) | How does the degree-eight query SoS do on z = e^s, alone and times softplus(s)? h(e^s) 14.144 (−0.79% vs exp), the best input without a prefactor; softplus(s) h(e^s) 14.203, worse than on the raw score (14.097) |

### Alternative attention mechanisms

| Folder | Question and findings |
| --- | --- |
| Fixed kernels: [fixed_linear](pretraining/alternative_attention/fixed_kernels/fixed_linear/README.md) | How much does the exponential kernel contribute beyond QK and attention-output RMSNorm? |
| Fixed kernels: [pointwise_attention](pretraining/alternative_attention/fixed_kernels/pointwise_attention/README.md) | Can a fixed function of the score replace or multiply exp? Alone, softplus (15.744) and sigmoid (16.135) trail exp (14.257) by 10% and 13%; as prefactors, softplus(s) exp(s) 14.132 (−0.88%) and sigmoid(s) exp(s) 14.186 (−0.50%) beat it, and exp(softplus(s)) 14.329 (+0.51%) does not. |
| Fixed kernels: [swish](pretraining/alternative_attention/fixed_kernels/swish/README.md) | Does swish, `s sigmoid(s)`, replace exp as a fixed score function? No: 18.393, 29% behind exp. |
| MLP: [score_mlp](pretraining/alternative_attention/mlp/score_mlp/README.md) | A conventional SiLU MLP of the score and the query token in place of exp, at widths `J = 4` and 8, against exp, query `m = 4` and fixed Taylor `m = 4`. |
| Piecewise kernels · Splines: [spline_attention](pretraining/alternative_attention/piecewise_kernels/splines/spline_attention/README.md) | A learned quartic B-spline of the score, static or query-dependent, in place of the degree-four polynomial, from four initial functions: started at Taylor it ties the polynomial; every other start is 6–22% behind. |
| Piecewise kernels · Negative-score branches: [split_score](pretraining/alternative_attention/piecewise_kernels/negative_score_branches/split_score/README.md) | Does a degree-eight query kernel need its own weights for negative scores? For the direct query polynomial a branch helps (`exp(s) p_t(0)` −0.85% against its control, −0.39% against exp); for the query SoS none does; exp of every score beats every branch on both. |

### Other runs

| Folder | Question and findings |
| --- | --- |
| [even_powers](pretraining/other/even_powers/README.md) | Even-only models finish near 14.62, beating full m = 4 but trailing full m = 8 by about 2%; odd orders with the intercept are 9.8% worse than even-only. |
| [order_gates](pretraining/other/order_gates/README.md) | Do independent query-dependent gates on each polynomial order help query + W decay attention? At m = 8 and 10 they end 8.4% and 7.1% worse than the ungated control. |
| [zero_constant](pretraining/other/zero_constant/README.md) | Does a structurally zero constant help? On softplus inputs SoS reaches 14.128 (−1.47% against a learned constant), static 14.192, query 14.250 (a tie); on raw scores it hurts: query +18.4%, static +21.4%, SoS +3.7% against raw-score controls. |

## Diagnostics

| Group | Folder | Question and findings |
| --- | --- | --- |
| Overfitting | [coefficient_oracle](diagnostics/overfitting/coefficient_oracle/README.md) | How do coefficient fits reveal capacity and conditioning, and can a dense generator distill the free solution and generalize to fresh sequences? Its fitting perplexity is on the batch it fits, not validation perplexity. |
| Overfitting | [taylor_backbone_fits](diagnostics/overfitting/taylor_backbone_fits/README.md) | How much can free, query-generator and static coefficients fit a fixed batch on one frozen backbone from the same start? From fitting PPL 15.60: free 1.003, query generator 8.622, static 15.565. |
| Continued pretraining | [learned_coefficient_continuation](diagnostics/continued_pretraining/learned_coefficient_continuation/README.md) | How does introducing learned static or query coefficients after Taylor or exp pretraining compare with coefficients learned from the start? |
| Continued pretraining | [forget_gate_continuation](diagnostics/continued_pretraining/forget_gate_continuation/README.md) | Does FoX improve Taylor continuation, including its no-RoPE recipe with projection weight decay? |
| Continued pretraining | [token_query_scale_continuation](diagnostics/continued_pretraining/token_query_scale_continuation/README.md) | Does a bounded per-token query scale with direction weight decay improve degree-four Taylor continuation? |
| Continued pretraining | [exp_query_fork](diagnostics/continued_pretraining/exp_query_fork/README.md) | Does a trained exp model gain from switching to a Taylor-initialized query polynomial when both branches get the same next 7,570 batches? No: the query branch ends at 13.2044 against exp's 13.1981 (+0.05%), behind at 27 of 28 evaluations. The switch costs +23.64 perplexity at the fork (37.86 against 14.22) and is within 1.1% after 100 updates. |
| Length extrapolation | [extrapolation_ablation](diagnostics/length_extrapolation/extrapolation_ablation/README.md) | Why does query attention break past 2,048 tokens on long documents: keys beyond the training distance, their RoPE phases, or their number? |
| Learning dynamics | [static_coefficient_dynamics](diagnostics/learning_dynamics/static_coefficient_dynamics/README.md) | How do the degree-eight static coefficients change from Taylor initialization, and what weight do they assign to the same negative score over training? |
| Learning dynamics | [query_residual_dynamics](diagnostics/learning_dynamics/query_residual_dynamics/README.md) | With an exponential prefactor, negative scores contribute very little to the query polynomial’s coefficient-bias gradients. With an additive exponential, the model learns a negative weight at score −4. |
| Learning dynamics | [weight_stability](diagnostics/learning_dynamics/weight_stability/README.md) | Squaring reduced the largest gradients and improved validation PPL at matched initialization. Penalizing near-zero weights reduced peak gradients in both signed models. Making only the first-token weight nonnegative had mixed PPL effects. |
| Learning dynamics | [query_parameter_dynamics](diagnostics/learning_dynamics/query_parameter_dynamics/README.md) | How do one middle-layer head's a, b, and W norms evolve in regular query polynomials at degrees 8 and 12, and do its coefficients vary across queries? |
| Learning dynamics | [sos_training_dynamics](diagnostics/learning_dynamics/sos_training_dynamics/README.md) | How do one middle-layer head's a, b, and W norms evolve in the completed sum-of-squares query-polynomial runs at degrees 8 and 12? |
| Learning dynamics | [learned_polynomials](diagnostics/learning_dynamics/learned_polynomials/README.md) | What weight w(s) does each model apply to its attention scores, at every layer and head? The degree-8 polynomials learn e^s at rate about 1, with a floor at low scores; degree-4 ones are less exponential; e^s h(z) is exponential at both degrees, with a steeper rate. |
| Input dependence | [calibration_mean](diagnostics/input_dependence/calibration_mean/README.md) | Replacing every head's query-conditioned polynomial with its calibration mean increases held-out PPL by 1.21–1.37% across the three degree-eight-core checkpoints. |
| Input dependence | [matched_calibration_mean](diagnostics/input_dependence/matched_calibration_mean/README.md) | On the same 4,800 held-out sequences, fixing each head to its calibration mean raises PPL by 1.29–1.42% across the three query models. Restoring Taylor coefficients in the learned static model raises PPL by 8.65%. |
