# Coefficient fits on a shared Taylor backbone

Opened 2026-12-07. How much can each coefficient parameterization fit a fixed batch when every fit uses the same
frozen backbone and starts from the same function? The
[coefficient-fitting topic](../../results/diagnostics/overfitting/coefficient_oracle/README.md) fit each family on its
own backbone. Here all three use the fixed Taylor model `r816ab0fbe119` at update 7,500 and the topic's first 256
evaluation sequences, starting at Taylor's `1/r!` (fitting PPL 15.60). Runs and pins: [selection.yaml](selection.yaml).

| Fit | Trainable parameters | Best fitting PPL | Gain |
| --- | ---: | ---: | ---: |
| Free per-token table (`rda6029c3286f`) | 550,502,400 | 1.003 | 2.744 nats |
| Query generator (`r1eef696f4e4a`) | 942,900 | 8.622 | 0.593 nats |
| Static table (`rc4a01e9b78d7`) | 1,050 | 15.566 | 0.002 nats |

Perplexity on the fitted batch itself; nothing here is held out.

- **Static gains 0.002 nats, as it does on its own trained backbone** (`rceea84f19f6b`, 15.649 → 15.618). One
  polynomial per head has almost nothing batch-specific to fit, whichever backbone it sits on.
- **The query generator reaches 8.62 from the Taylor model.** Fit from the trained query model on that model's own
  backbone (`rc95f2055e96d`), the same generator reached 8.02.
- **Per-token freedom is what fits:** the free table memorizes the batch.

**Runs.**
- Static: the table starts at Taylor's exact coefficients.
- Generator: `r2b22f2ff6461`'s recipe's diagonal tanh query generator, attached to the Taylor backbone at its own
  initialization. Its amplitude starts at zero, so its coefficients start at Taylor's. Every backbone array is the
  parent's; on the GPU the attached model's NLL matched the parent's within 9.1e-4 per sequence.
- All three use the topic's optimizer and stopping rule: Adam at learning rate 0.01 in factorial coordinates for the
  tables and 0.001 for the generator, a tenfold decay on a plateau, and 500 confirmation updates.

**Limits.**
- One batch and one seed. Fitting perplexity measures capacity on these sequences, not generalization.
- The fits stop at different updates: static and free 2,500, the generator 5,474.

**Placing.** A matched-backbone section in the coefficient-fitting topic, with these two runs added to its selection.
