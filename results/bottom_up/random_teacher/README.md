# Can a static signed polynomial student better fit a polynomial teacher?

Opened 2026-12-02. Each of three random backbones is evaluated with two frozen kernels, a random static signed degree-four polynomial per head and an exponential. An independently initialized student from each family learns by next-token prediction on the same sampled corpus for a given teacher. [Study method and launch commands](../../../experiments/bottom_up/README.md#random-transformer-teachers)

## Evaluation

At steps 0, 128, 512, 1,024 and 2,048, both models see exactly the same teacher-sampled test prefixes. We calculate KL(teacher ‖ student) over the complete 128-token vocabulary at each of 64 positions, then average across 512 held-out sequences. Lower is better. A positive exponential-minus-polynomial terminal difference favors the polynomial student. The teacher-swap diagnostic changes just the attention kernel of the frozen teacher, keeping the same inputs and backbone. The negative fraction counts strictly negative weights over all actual causal token pairs, averaged over the twelve heads. KL to uniform gives a reference for the size of the prediction signal. Each run's teacher_kl.json holds per-position means and teacher checks. [Run selection](selection.yaml)

Regenerate the tables and figure from the repository root in the locked environment with `python -m results.bottom_up.random_teacher.summarize`. After new measurements are added, run `python -m scaffolds.records refresh results/bottom_up/random_teacher` and then run the summary with `--pin-kl`.

![Teacher-to-student KL against the number of sampled training tokens](teacher_kl.png)
