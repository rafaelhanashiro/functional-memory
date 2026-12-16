At update 500, split query was 2.45 PPL ahead of standard query. By 600 it was 1.13 behind. Yet with the backbone fixed, coefficient steps 2–4 together lowered loss on the same 256 held-out sequences in **all 24 checks** from update 500 onward.

We replayed two spikes from their saved states and evaluated all 19 validation batches. In **Block one head**, we stopped the gradient through a single head at the first token of one sequence when updating the backbone. The forward pass and all four coefficient updates stayed the same.
