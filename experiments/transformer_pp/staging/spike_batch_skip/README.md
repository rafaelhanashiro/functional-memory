# Leaving out update 6,376's batch (Transformer++)

Opened 2026-12-03.

**Question.** Update 6,376's batch spikes the gradient of every Transformer++ model; here its pre-clip norm is 14.5
times the running median for exp and 10 times for `e^s h_t(z)`. Does training without it change the final
perplexity? For exp and the query SoS `e^s h_t(z)` (degree-eight core, `z = softplus(s)`) at `d_K` 64 and the
recipe's learning rate, each parent continues from its state before that update to update 7,570 twice, on its own
schedule: with the batch (replay) and without it (skip, whose update k reads the parent's batch k + 1)
([methods and launch](../../README.md#leaving-out-the-batch-of-update-6376)).

Validation perplexity:

| Model, checkpoint | Parent | Replay | Skip | Skip − replay |
| --- | ---: | ---: | ---: | ---: |
| exp, update 6,500 | 14.5619 | 14.5619 | 14.5591 | −0.0027 (−0.019%) |
| exp, best (update 7,500) | 14.2352 | 14.2352 | 14.2343 | −0.0009 (−0.006%) |
| exp, terminal | 14.2376 | 14.2377 | 14.2380 | +0.0003 (+0.002%) |
| `e^s h_t(z)`, update 6,500 | 14.3913 | 14.3911 | 14.3900 | −0.0011 (−0.008%) |
| `e^s h_t(z)`, best (update 7,500) | 14.0669 | 14.0670 | 14.0647 | −0.0022 (−0.016%) |
| `e^s h_t(z)`, terminal | 14.0689 | 14.0687 | 14.0689 | +0.0001 (+0.001%) |

Runs: exp parent `rfca621384a93`, replay `r9ab3d70a20b7`, skip `r0c649f9fdd1e`; `e^s h_t(z)` parent
`raeaa47865867`, replay `r88cd0e8185c9`, skip `rb6e0384dadb8`.

- **Leaving out the batch does not change either model's final perplexity.** The skip's best is 0.006% (exp) and
  0.016% (`e^s h_t(z)`) below the replay's, and its terminal is within 0.002%, against seed noise of 0.6–0.7% at
  `d_K` 64.
- **The spike costs a little, briefly.** Without the batch, exp is 0.019% and `e^s h_t(z)` 0.008% better at update
  6,500; the gap closes by the end of the schedule.
- **The polynomial-versus-exp gap is unchanged.** `e^s h_t(z)`'s best is 1.18% below exp's with the batch and 1.19%
  without it.
- **A replay reproduces its parent** within 1.3 × 10^-5 in validation NLL, including the `e^s h_t(z)` replay on a
  B200 against its parent's H100 run with older code.
- **Spikes follow batches.** Exp's milder event at update 7,176 (5.6 times its median) recurs in its replay at 7,176
  and in its skip at 7,175, the update that reads the same batch.

## Limits

- One batch, one seed and one continuation per arm, at the recipe's rate. Any change to the batches moves the
  trajectory, so differences this small do not separate the spike batch from leaving out any batch.
- The exp parent reruns `r6a76e7fbde45` (14.257 best), which predates gradient-event capture, with the exp
  row-maximum shift and head RMSNorm's max-abs prescale (the same function); it reaches 14.235.
- The skip's last update reads batch 7,571, which no run has seen.
- The exp runs trained on a B300; the `e^s h_t(z)` arms on a B200 and their parent on an H100.

## Open question

None; the decision is where to place the topic.

Refresh the selection after the runs' scientific files change:

```bash
scaffolds/transformer/.venv/bin/python -m scaffolds.records refresh experiments/transformer_pp/staging/spike_batch_skip
```
