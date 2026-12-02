We took a static model's step-500 checkpoint and continued training to step 2k on two different variants:
- Continue training the entire model.
- Freeze the poly coefficients and train the backbone.

At step 2k, validation PPL was 19.836 with the entire model trainable and 19.850 with the coefficients frozen (0.014 higher).

We also measured how much the attention output (post RMSNorm) changes if we remove the negative weights.

Across 32 validation sequences, the mean relative change in head output was 4.66% at step 500. At step 2k it was 5.78% with trainable coefficients and 3.11% with frozen coefficients.
