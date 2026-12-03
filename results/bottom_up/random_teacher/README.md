# Can a static signed polynomial student better fit a polynomial teacher?

Opened 2026-12-02. Each of three random backbones is evaluated with two frozen kernels, a random static signed degree-four polynomial per head and an exponential. An independently initialized student from each family learns by next-token prediction on the same sampled corpus for a given teacher. [Study method and launch commands](../../../experiments/bottom_up/README.md#random-transformer-teachers)

## Findings

After 4,194,304 sampled training tokens per student, the static polynomial student had slightly lower mean KL on both teacher families. Each column averages the same three teacher seeds. A uniform predictor supplies a scale for how predictable the random teacher is from its prefix.

| Teacher | Static polynomial student | Exponential student | Uniform predictor | Polynomial student wins |
| --- | ---: | ---: | ---: | ---: |
| Random signed polynomial | 0.02320 | 0.02358 | 0.02541 | 2 of 3 |
| Exponential | 0.01688 | 0.01766 | 0.02514 | 2 of 3 |

The polynomial teachers assigned negative weights to 42.8%, 66.0% and 48.9% of causal token pairs across their heads. On those teachers, the polynomial student's average advantage was 0.00038 nats per token, about 1.6% of the exponential student's KL. The advantage changed sign on seed 37. It also appeared on average for exponential teachers, so these results do not establish a benefit specific to matching the teacher's attention family. Both students were still improving on average at the final checkpoint. Only one student initialization and one corpus were used per teacher seed. [Paired results by seed](paired_terminal.csv) · [Learning curves](learning_curves.csv)

## Evaluation

At steps 0, 128, 512, 1,024 and 2,048, both models see exactly the same teacher-sampled test prefixes. We calculate KL(teacher ‖ student) over the complete 128-token vocabulary at each of 64 positions, then average across 512 held-out sequences. Lower is better. A positive exponential-minus-polynomial terminal difference favors the polynomial student. The teacher-swap diagnostic changes just the attention kernel of the frozen teacher, keeping the same inputs and backbone. The negative fraction counts strictly negative weights over all actual causal token pairs, averaged over the twelve heads. KL to uniform gives a reference for the size of the prediction signal. Each run's teacher_kl.json holds per-position means and teacher checks. [Run selection](selection.yaml)

Regenerate the tables and figure from the repository root in the locked environment with `python -m results.bottom_up.random_teacher.summarize`. After new measurements are added, run `python -m scaffolds.records refresh results/bottom_up/random_teacher` and then run the summary with `--pin-kl`.

![Teacher-to-student KL against the number of sampled training tokens](teacher_kl.png)
