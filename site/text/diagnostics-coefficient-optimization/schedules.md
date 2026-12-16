**Standard** updates all parameters together on 256 sequences. **Split** takes one coefficient step on each of four groups of 64. **Repeat** takes four steps on the same 256 sequences, processing four times as many tokens.

In both variants the backbone updates once on the mean of the four gradients, each computed with the latest coefficients. We clip the backbone and coefficient gradients separately. The query projections also receive [weight decay](runs-coefficient-optimization.html) four times per backbone update.
