# Can a static signed polynomial student better fit a polynomial teacher?

Opened 2026-12-02. Each of three random backbones is evaluated with two frozen kernels, a random static signed degree-four polynomial per head and an exponential. An independently initialized student from each family learns by next-token prediction on the same sampled corpus for a given teacher. [Study method and launch commands](../../../experiments/bottom_up/README.md#random-transformer-teachers)

## Narrow two-layer fixed-polynomial teachers at temperature 0.05

To isolate kernel shape flexibility without multi-head subtraction or high-degree random-coefficient saddles, we paired two fixed signed polynomials against exponential teachers on the same three two-layer, one-head narrow-key Transformer++ backbones (`hidden_size = 32`, `qk_head_dim = 4`, `value_head_dim = 32`, SwiGLU width 96, vocabulary 64, context 64, ~27.4k parameters, sampling temperature `0.05`). Both polynomial setups assign the same fixed curve to both layers of the teacher (`p(s) = s` or `p(s) = 1 + s - s^2`), while the degree-four polynomial student still learns per-head direct coefficients independently from standard Taylor initialization (`[1, 1, 1/2, 1/6, 1/24]`). All 18 students trained on 16,777,216 sampled next tokens each (`lr = 3e-3` cosine-decayed to `3e-4` over 8,192 updates, `weight_decay = 0.01`).

The static polynomial student beat the exponential student on **all three seeds of both fixed-polynomial setups**, while both architectures matched the shared paired exponential teachers to 99.0% of the uniform KL gap. Columns give mean held-out KL in nats per token across seeds 11, 23, and 37; lower is better.

| Teacher (`L=2, H=1, d=32, d_K=4, V=64, T=0.05`) | Student | 4.19M tokens | 8.39M | 12.58M | 16.78M | Uniform gap closed | Unigram gap closed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed linear `p(s) = s` | Static polynomial | 0.2086 | 0.0882 | 0.0577 | **0.0417** | **97.9%** | **97.3%** |
| Fixed linear `p(s) = s` | Exponential | 0.6873 | 0.6280 | 0.5932 | 0.5794 | 70.8% | 62.3% |
| Fixed concave `p(s) = 1 + s - s^2` | Static polynomial | 0.7169 | 0.6301 | 0.5910 | **0.5747** | **70.1%** | **62.9%** |
| Fixed concave `p(s) = 1 + s - s^2` | Exponential | 0.8889 | 0.8328 | 0.7977 | 0.7834 | 59.2% | 49.5% |
| Paired exponential control | Static polynomial | 0.0677 | 0.0397 | 0.0254 | 0.0189 | 99.0% | 98.7% |
| Paired exponential control | Exponential | 0.0683 | 0.0394 | 0.0252 | 0.0187 | 99.0% | 98.7% |

- **Fixed signed linear `p(s) = s` (49.2% negative weights, teacher perplexity 8.80):** the polynomial student achieved **13.9× lower mean KL** (`0.0417` vs `0.5794`; per-seed KL `0.0270` vs `0.5571`, `0.0258` vs `0.4914`, and `0.0722` vs `0.6899`). Starting from Taylor initialization, every layer of all three polynomial students converged to the exact normalized teacher shape `[0.00, 1.00, 0.00, 0.00, 0.00]`. [Per-seed results](narrow_l2_linear_paired_terminal.csv) · [Per-run curves](narrow_l2_linear_learning_curves.csv) · [Run selection](narrow_l2_linear.yaml)
- **Fixed concave signed `p(s) = 1 + s - s^2` (34.9% negative weights, teacher perplexity 9.36):** the polynomial student won on all three seeds with **0.2088 nats lower mean KL** (`0.5747` vs `0.7834`; per-seed advantages `0.2607`, `0.0893`, and `0.2764` nats). On seeds 11 and 37 both layers flipped their quadratic coefficient negative (`c_2` from `+0.50` to `-0.64..-0.89`) while suppressing `c_3, c_4`; on seed 23 layer 0 flipped negative (`-0.87`) while layer 1 remained positive (`+0.44`), corresponding to that seed's smaller margin. [Per-seed results](narrow_l2_concave_paired_terminal.csv) · [Per-run curves](narrow_l2_concave_learning_curves.csv) · [Run selection](narrow_l2_concave.yaml)
- **Paired exponential control (teacher perplexity 10.28):** both students closed 99.0% of the uniform gap (`0.0189` poly vs `0.0187` exp, with exp ahead by `0.00039` and `0.00003` nats on seeds 11 and 37 and poly ahead by `0.00002` nats on seed 23), and the polynomial students stayed near Taylor initialization.

![Held-out KL for narrow two-layer fixed linear p(s) = s and exponential teachers](narrow_l2_linear_teacher_kl.png)

![Held-out KL for narrow two-layer fixed concave p(s) = 1 + s - s^2 and exponential teachers](narrow_l2_concave_teacher_kl.png)

Regenerate with `python -m results.bottom_up.random_teacher.summarize --narrow-l2-linear` and `--narrow-l2-concave` (add `--pin-kl` after refreshing selections).

## Two layers and degree eight at temperature 0.1

The exponential student finished with slightly lower held-out KL on all three degree-eight polynomial teachers. Both students trained on the same 16,777,216 sampled targets per teacher. Columns give mean KL in nats per token across the three seeds. The last column gives the percentage of the gap from uniform predictions to the teacher that each student closed at the terminal checkpoint.

| Teacher | Student | 4.19M tokens | 8.39M | 12.58M | 16.78M | Uniform gap closed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Degree-eight polynomial | Static degree-eight polynomial | 1.5816 | 1.5526 | 1.5311 | 1.5142 | 23.1% |
| Degree-eight polynomial | Exponential | 1.5764 | 1.5476 | 1.5267 | 1.5098 | 23.4% |
| Exponential | Static degree-eight polynomial | 0.4343 | 0.4011 | 0.3736 | 0.3458 | 83.0% |
| Exponential | Exponential | 0.4227 | 0.3869 | 0.3548 | 0.3199 | 84.2% |

At 16.78M tokens exp's KL advantage on the polynomial teachers was 0.0037, 0.0040 and 0.0057 nats per token for seeds 11, 23 and 37. Its mean KL was about 0.30% lower. On exponential teachers, exp had lower KL in two of three seeds. All twelve students improved from the penultimate to the terminal checkpoint.

The two-layer polynomial teachers had a conditional perplexity of 17.85, close to 17.80 for the three-layer degree-four teachers at the same temperature. The matching polynomial student's fraction of the uniform gap closed fell from 41.2% to 23.1%. Degree and depth changed together, and new teachers generated the sequences. The comparison measures their combined effect at this budget. It leaves open the effect of each change individually and the eventual fit. [Per-seed results](two_layer_degree_8_paired_terminal.csv) · [Per-run curves](two_layer_degree_8_learning_curves.csv) · [Run selection](two_layer_degree_8.yaml)

![Held-out KL for two-layer polynomial and exponential students](two_layer_degree_8_teacher_kl.png)

Regenerate with `python -m results.bottom_up.random_teacher.summarize --two-layer-degree-8`. When selecting new runs, refresh the collection's selections and add `--pin-kl` to pin their conditional KL measurements.

## Sampling the teacher at temperature 0.1

Twelve fresh students trained on 16,777,216 sampled next tokens each. Temperature applies only to the teacher's final vocabulary logits during sampling and evaluation. Students learn from token IDs by ordinary next-token prediction. Teacher weights, student initialization seeds, random sampling streams, model sizes, token budget and learning-rate schedules match the temperature-1 comparison. Each student pair uses identical training sequences and 32,768 held-out next-token distributions for its teacher.

Lowering the temperature reduced the polynomial teachers' conditional perplexity from 124.8 to 17.8 effective next-token choices; for exponential teachers it fell from 124.8 to 18.4. At temperature 0.1 the teachers assigned their most likely token 29.2% and 28.4% probability on average, respectively. Perplexity is the exponential of mean teacher entropy over the held-out prefixes and three seeds.

| Teacher | Student | T=0.1 KL at 4.19M | T=0.1 KL at 16.78M | Uniform gap closed at T=0.1 | Uniform gap closed at T=1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Signed polynomial | Static polynomial | 1.2268 | 1.1605 | 41.2% | 14.4% |
| Signed polynomial | Exponential | 1.2267 | 1.1625 | 41.1% | 12.1% |
| Exponential | Static polynomial | 0.3919 | 0.3348 | 82.7% | 45.3% |
| Exponential | Exponential | 0.3868 | 0.3296 | 83.0% | 46.5% |

KL is measured in nats per target token. For comparison across temperatures, the fraction closed is one minus mean student KL divided by mean uniform-predictor KL, at the same budget of 16.78M tokens. Uniform KL at temperature 0.1 was 1.973 for polynomial teachers and 1.938 for exponential teachers. A predictor using only training-set token frequencies had KL of 1.829 and 1.736, respectively. On polynomial teachers the learned students closed 36.6% (poly) and 36.4% (exp) of the gap from this frequency-only predictor to the teacher.

Both architectures recovered more of the teachers' departure from uniform at the lower temperature. On signed polynomial teachers the polynomial student's 0.17% lower mean terminal KL came from seed 37; exp won on seeds 11 and 23. On exponential teachers exp won on all three seeds. With similar teacher entropies, the larger difference was between the two teacher families: both students fit the exponential teachers much more closely. All twelve terminal KLs improved over the preceding checkpoint. This comparison covers three teacher seeds and one finite training budget. [Per-seed results](temperature_01_paired_terminal.csv) · [Per-run curves](temperature_01_learning_curves.csv) · [Run selection](temperature_01.yaml)

![Student KL for polynomial and exponential teachers at temperature 0.1](temperature_01_teacher_kl.png)

Regenerate with `python -m results.bottom_up.random_teacher.summarize --temperature-01`. When selecting new runs, refresh the selection and add `--pin-kl` to pin their conditional KL measurements.

## Findings

After 4,194,304 sampled training tokens per student, the static polynomial student had slightly lower mean KL on both teacher families. Each column averages the same three teacher seeds. A uniform predictor supplies a scale for how predictable the random teacher is from its prefix.

| Teacher | Static polynomial student | Exponential student | Uniform predictor | Polynomial student wins |
| --- | ---: | ---: | ---: | ---: |
| Random signed polynomial | 0.02320 | 0.02358 | 0.02541 | 2 of 3 |
| Exponential | 0.01688 | 0.01766 | 0.02514 | 2 of 3 |

The polynomial teachers assigned negative weights to 42.8%, 66.0% and 48.9% of causal token pairs across their heads. On those teachers, the polynomial student's average advantage was 0.00038 nats per token, about 1.6% of the exponential student's KL. The advantage changed sign on seed 37. It also appeared on average for exponential teachers, so these results do not establish a benefit specific to matching the teacher's attention family. Both students were still improving on average at the final checkpoint. Only one student initialization and one corpus were used per teacher seed. [Paired results by seed](paired_terminal.csv) · [Learning curves](learning_curves.csv)

## Continuing the fits to 16.78M tokens

All twelve students continued from update 2,048 with their original parameters and Adam state. Each saw 12,582,912 fresh sampled tokens at a constant learning rate of 0.0001, the endpoint of the original cosine schedule. Teacher parameters, validation and test prefixes stayed fixed. The table gives mean held-out KL in nats per predicted token across the three teacher seeds; lower is better.

| Teacher | Student | 4.19M tokens | 8.39M | 12.58M | 16.78M |
| --- | --- | ---: | ---: | ---: | ---: |
| Signed polynomial | Static polynomial | 0.02320 | 0.02270 | 0.02222 | 0.02175 |
| Signed polynomial | Exponential | 0.02358 | 0.02300 | 0.02261 | 0.02234 |
| Exponential | Static polynomial | 0.01688 | 0.01575 | 0.01464 | 0.01376 |
| Exponential | Exponential | 0.01766 | 0.01581 | 0.01442 | 0.01344 |

On signed polynomial teachers the polynomial student's average advantage grew from 0.00038 to 0.00060 nats per token. It won on seeds 11 and 23; the exponential student won on seed 37. At the endpoint the students had closed 14.4% (poly) and 12.1% (exp) of the KL gap between uniform predictions and the teacher. On exponential teachers, exp moved ahead on average, closing 46.5% of the gap versus 45.3% for poly. The exponential student's larger win on seed 11 outweighed the polynomial student's two smaller wins. All twelve finished with lower KL than at 12.58M tokens.

This fixed-budget comparison measures joint progress from more updates and more fresh data under the stated schedule. Three teacher seeds, one training stream and student initialization per seed, and a continuing decrease in KL leave the eventual fit open. [Paired terminal results](extension_paired_terminal.csv) · [Per-run learning curves](extension_learning_curves.csv) · [Run selection](extension.yaml)

![Held-out KL from 4.19M to 16.78M cumulative training tokens](extension_teacher_kl.png)

Regenerate these outputs with `python -m results.bottom_up.random_teacher.summarize --extension`. When selecting new runs, refresh the collection's selections, then add `--pin-kl` to pin their conditional KL measurements.

## Evaluation

At steps 0, 128, 512, 1,024 and 2,048, both models see exactly the same teacher-sampled test prefixes. We calculate KL(teacher ‖ student) over the complete 128-token vocabulary at each of 64 positions, then average across 512 held-out sequences. Lower is better. A positive exponential-minus-polynomial terminal difference favors the polynomial student. The teacher-swap diagnostic changes just the attention kernel of the frozen teacher, keeping the same inputs and backbone. The negative fraction counts strictly negative weights over all actual causal token pairs, averaged over the twelve heads. KL to uniform gives a reference for the size of the prediction signal. Each run's teacher_kl.json holds per-position means and teacher checks. [Run selection](selection.yaml)

Regenerate the tables and figure from the repository root in the locked environment with `python -m results.bottom_up.random_teacher.summarize`. After new measurements are added, run `python -m scaffolds.records refresh results/bottom_up/random_teacher` and then run the summary with `--pin-kl`.

![Teacher-to-student KL against the number of sampled training tokens](teacher_kl.png)
