**Training sequence.** Sample a training customer $c$ and start hour $t$ uniformly. The $L+H$ readings $x_j=X_{c,t+j-1}$ cover $L=336$ hours of history and a forecast horizon of $H=96$ hours.

$$
x=(\underbrace{x_1,\ldots,x_L}_{\text{history}},
   \underbrace{x_{L+1},\ldots,x_{L+H}}_{\text{future}})
$$

**Patches.** Split the first $L$ readings into non-overlapping patches of $P=8$ hours each. There are $N=L/P=42$ patches.

$$
p_i=(x_{(i-1)P+1},\ldots,x_{iP})
$$

**Normalization.** For each patch $i$, we compute the mean $\mu_i$ and scale $s_i$ from $x_1,\ldots,x_{iP}$. We use these two scalars for all $P$ readings in the patch.

$$
\tilde p_i=\frac{p_i-\mu_i\mathbf{1}_P}{s_i}\in\mathbb R^P
$$

Here $\mathbf{1}_k$ denotes the vector of $k$ ones.
