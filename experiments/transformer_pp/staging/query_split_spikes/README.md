# Where the split query run lost its lead

Opened 2026-12-15. Does the gradient at update 598 explain the validation
setback around 600, and does preventing that spike help later?

![How the two parameter groups affected validation and how long the gain from changing 598 lasted](query_split_spikes.png)

## What happened

The split query run (`r28dc68b54473`) divides a batch of 256 sequences into
four groups. Each group updates the coefficient generator. The backbone
stays fixed until the end of the batch, when it takes one clipped AdamW
step on the mean of the four raw backbone gradients. The comparison uses
the regular query model (`r25fffc16c2f3`) with one update per batch.

At 598 the four coefficient updates alone improved validation PPL from
37.323 to 37.318. Applying the backbone update alone raised it to 39.929.
Applying both gave 39.923. At 603 the same pattern recurred. The four
corresponding values were 38.482, 38.464, 41.751 and 41.725. These
comparisons use all 19 validation batches and start independently from
the saved state before each spike (`r63edab72ee89`).

**Update 598.** The third group produced a backbone gradient norm of
40.96. With the starting coefficient parameters on the same inputs, the
norm was 0.516. The main contributor was the first token of sequence 31
in that group, layer 7, head 2 (zero-based). Its weight was −0.01117 with
the starting parameters and −0.000069 with the updated ones. Its output
RMS fell from 0.01768 to 0.000110, below the 0.001 floor. The two weights
had the same sign. Stopping the gradient at this single head output
reduced the group's backbone gradient norm to 0.553.

There was also an indirect effect through earlier layers. At this head
the score moved from −0.9560 to −0.9341 while the backbone parameters
were fixed. Evaluating the starting polynomial at the new score gives
approximately +0.00085. Evaluating the new polynomial at the old score
gives −0.01209. The score shift accounts for most of the move toward
zero in this comparison. These substitutions use the reconstructed polynomial terms and
hold the realized coefficients fixed, including their input dependence.

**Update 603.** The first group already had a norm of 33.84 before
any coefficient update within the batch. The largest contributor was
again at the first token (sequence 23, layer 0, head 1). Its output
RMS was 0.00411, above the floor. Stopping its gradient reduced the
norm to 2.21. Reusing the initial coefficients across all four groups
left the averaged backbone gradient norm at 8.48 and PPL at 41.72.

## Does one head explain the validation loss increase?

Yes, for these two updates. In `rbbd5bbb6875a` we replayed the four
coefficient updates unchanged. We held a single head output constant
only when differentiating the loss with respect to the backbone. That
output was still present in the forward pass. In the matched control,
the same program allowed every gradient to flow. The control reproduced
both full validation losses within 0.0000001 nats per token.

At 598 this reduced the mean backbone gradient's norm from 10.244 to
0.453 and validation PPL from 39.923 to 37.190. At 603 the corresponding
changes were 8.482 to 0.812 and 41.725 to 38.114. Each time, the
intervention turned a validation loss increase into a decrease. This
includes the effect on gradient clipping and AdamW. We chose the two
outputs after observing the spikes, so this test alone does not give
a training rule.

## Paired continuation

From the state at 597, `r3a6cd945f4d2` changed only the backbone gradient
at update 598. All four groups used the starting coefficient parameters
when computing that gradient. Both runs applied the original coefficient
updates and optimizer moments, then resumed the split schedule at 599
with the same packed batches and random keys. At 600, the changed run
reached 36.95 PPL, the replay reached 38.90 and regular query reached
37.77. By 630 the changed run was behind, and at 700 the two replays
were within 0.023 PPL. At 800 the changed run was ahead by 0.546 PPL,
two steps after a new spike in the replay control. By 900 the gap was
0.087. The changed run had its own gradient spike at 962.

By 1,000, the two replays reached 26.134 PPL (ordinary split update)
and 26.121 (changed at 598). Both trailed the regular query run at
25.838. The original split run reached 26.381 at this point. The
difference between the archived run and its replay is much larger
than the remaining 0.014 PPL advantage. The open question is why the
deficit persists after the immediate effect of the spike fades.

## Limits

Numerical sensitivity matters here. Two independent compilations gave a
gradient norm of 0.45 at 598 and failed the replay check. Reusing the
verified GPU compilation cache or its per-fusion tuning results allowed
the checks to pass. The accepted replays reproduced both archived
gradient norms within 0.000002.
The paired control matched the archived validation loss at 600 within
0.00016 nats per token. Its complete state at 602 differed from the
archived state, so both branches continued independently. Neither
recreated the original 603 spike during that continuation. The isolated
603 result comes from restoring the saved 602 state. This is one
trajectory and cannot establish how much of the terminal PPL gap comes
from the two events.

## Reproduction

The [study instructions](../../README.md#split-query-near-updates-598-and-603)
describe the Kennel jobs. The recipes pin the source states, data and
random keys. The event checkpoints at 597 and 602 belong to the parent
run and are required for replay. From the repository root, use the
Transformer environment to regenerate and test the figure.

```bash
python -m experiments.transformer_pp.staging.query_split_spikes.plot
python -m pytest -q experiments/transformer_pp/staging/query_split_spikes/tests
```
