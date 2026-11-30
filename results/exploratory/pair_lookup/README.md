# Does reversing a token pair flip attention scores?

Opened 2026-11-30. Each held-out example supplies four records and one lookup. The two views of an example share all records, their values, the answer cue, and the correct answer. Only the two lookup symbols exchange positions. The 4,096 held-out record prefixes are distinct and none occurs in either the training or the checkpoint-selection corpus. See the [study](../../../experiments/pair_lookup/README.md) for the task and training protocol.

## Findings

Every model chose value token 22 as its most likely answer on every held-out example, in both orders. This gave 506 correct out of 4,096 (12.35%). Guessing uniformly among the eight value tokens averages 12.5%. Choosing randomly among the four values displayed in the records would already reach 25%. The answer losses were close to the uniform prediction's 2.0794 nats, even as full-sequence validation loss fell. All four validation-best checkpoints were at the terminal update, 4,000. An independent forward pass on the checkpoint-selection split reproduced every recorded validation loss within 0.0000021 nats per token. [Run and answer table](summary.csv)

In the mixed-order polynomial model, some **within-pair** scores changed sign under reversal. The lowest head alignment was −0.277, with opposite signs on 59.3% of examples. For the **answer cue against the same stored value**, all 12 head alignments were at least +0.9995. At most 8 of the 4,096 examples in any head both flipped this score and kept the target above all three distractor values in both views. The mixed-order softmax model's retrieval alignments were also close to +1 (minimum +0.9977). [Per-head measurements](heads.csv)

![Alignment of paired scores in the two mixed-order models](score_alignment.png)

**Open question.** Can the ordered control first learn to select the correct stored value with full next-token supervision? Retrieval failed in both training conditions and both attention families at this seed and budget, so these runs leave the sign-reversal hypothesis for successful retrieval open.

## Measurements

- **Within-pair score.** In each view, take the score from the second lookup symbol to the first. This compares the two allowable directions at the same pair of causal positions.
- **Retrieval score.** Take the score from the answer cue to the correct stored value, keeping that very same key and causal positions in both views. The first layer's cue has seen no other tokens when its query is projected, so this particular score must be identical across views in that layer.
- **Reversal.** For paired scores $a,b$, report the fraction with opposite signs, each view's root-mean-square magnitude, and the alignment $2 E[ab] / E[a^2+b^2]$. Alignment is −1 for equal and opposite scores and +1 for identical nonzero scores.
- **Retrieval preference.** For each head, count the examples where the correct stored value receives more attention than every other stored value in both views. Also count the joint event where that same head changes the sign of the correct value's score on that example. A head can prefer the correct value among the four and still give it little total weight. The head table includes its actual mean weight in both views.

The measurements use post-RoPE scaled dot products and effective attention weights from the trained model. The probe verifies that multiplying the recovered weights by the original values reconstructs the attention outputs. Coordinates in the head table are zero-based. Each model is evaluated at the checkpoint with the lowest full-sequence validation loss. The selection lists all four run IDs.

## Regeneration

From the repository root, run the following in the locked Transformer environment. The tables read committed per-run probe measurements and require no checkpoint.

```bash
python -m results.exploratory.pair_lookup.summarize
python -m results.exploratory.pair_lookup.plot
```

To remeasure a retained checkpoint on Kennel, run the following in a Slurm allocation for each explicitly selected run.

```bash
JAX_PLATFORMS=cpu python -m results.exploratory.pair_lookup.probe "experiments/pair_lookup/runs/$run_id"
```
