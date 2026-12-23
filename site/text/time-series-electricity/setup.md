**Training sequence.** Sample a training customer $c$ and start hour $t$ uniformly. The $L+H$ readings $X_j=X_{c,t+j-1}$ cover $L=336$ hours of history and a forecast horizon of $H=96$ hours.

$$
X=(\underbrace{X_1,\ldots,X_L}_{\text{history}},
   \underbrace{X_{L+1},\ldots,X_{L+H}}_{\text{future}})
$$

**Patches.** Split the first $L$ readings into non-overlapping patches of $P=8$ hours each. There are $N=L/P=42$ patches.

$$
p_i=(X_{(i-1)P+1},\ldots,X_{iP})
$$

**Normalization.** For each patch $i$, we compute the mean $\mu_i$ and scale $s_i$ from $X_1,\ldots,X_{iP}$. We use these two scalars for all $P$ readings in the patch.

$$
\tilde p_i=\frac{p_i-\mu_i\mathbf{1}_P}{s_i}\in\mathbb R^P
$$

Here $\mathbf{1}_k$ denotes the vector of $k$ ones.
