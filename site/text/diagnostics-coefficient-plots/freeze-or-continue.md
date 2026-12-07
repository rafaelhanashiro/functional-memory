We took a static model's step-500 checkpoint and continued training to step 2k on two different variants:
- Continue training the entire model.
- Freeze the poly coefficients and train the backbone.

We also measured how much the <button type="button" class="definition-term" popovertarget="head-output-change" aria-describedby="head-output-change">attention output (post RMSNorm) changes</button> if we remove the negative weights.
