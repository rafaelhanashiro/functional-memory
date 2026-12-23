Suppose $n$ keys tie for the best score and all others fall outside the radius. Before mixing, each of those keys gets weight $1/n$ under **L1** and approximately $1/\sqrt n$ under **L2**. With four tied keys that is $0.25$ versus $0.5$.

L1 makes each power sum to one. The mixed weights sum to $a_{i,8}+a_{i,1}$, which can be negative. L2 gives each power approximately unit Euclidean norm.

For a token of width $d$, each head learns

$$
a_{i,p}=b_p+\frac{\theta_p^\top h_i}{\sqrt d},
\qquad R=\operatorname{softplus}(\rho)+10^{-6}.
$$

We initialize $R=6$, both $\theta_p$ vectors at zero and $(b_8,b_1)=(1,0)$. Both variants start with the eighth power alone and use fused Triton kernels.
