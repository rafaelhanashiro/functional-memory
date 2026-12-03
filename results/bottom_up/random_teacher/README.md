# Can a static signed polynomial student better fit a polynomial teacher?

Opened 2026-12-02. Each of three random backbones is evaluated with two frozen kernels, a random static signed degree-four polynomial per head and an exponential. An independently initialized student from each family learns by next-token prediction on the same sampled corpus for a given teacher. [Study method and launch commands](../../../experiments/bottom_up/README.md#random-transformer-teachers)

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
