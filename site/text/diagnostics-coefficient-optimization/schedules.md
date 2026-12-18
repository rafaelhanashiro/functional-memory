- **Standard** updates all parameters once on 256 sequences.
- **Split** takes one coefficient step on each of four groups of 64.
- **Repeat** takes four coefficient steps on the same 256 sequences.

Split and Repeat average four backbone gradients, each computed with the latest coefficient parameters, for one backbone update. Both clip backbone and coefficient gradients separately.
