We took a static model's step-500 checkpoint and continued training to step 2k on two different variants:
- Continue training the entire model.
- Freeze the poly coefficients and train the backbone.

[add results]

We also measured how much the attention output (post RMSNorm) changes if we remove the negative weights.

[add results]
