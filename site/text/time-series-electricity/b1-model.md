Suppose $n$ keys tie for the best score and all others fall outside the radius. Before mixing, each of those keys gets weight $1/n$ under **L1** and $1/\sqrt n$ under **L2**. With four tied keys that is $0.25$ versus $0.5$.

L1 makes each power sum to one. The mixed weights sum to $a_1(x_i)+a_2(x_i)$, which can be negative. L2 gives each power unit Euclidean norm.

Each head learns two affine functions of the normalized residual stream and a radius $R$.

$$
a_r(x_i)=b_r+\frac{w_r^\top x_i}{\sqrt d},\quad r\in\{1,2\},
\qquad R=\operatorname{softplus}(\rho).
$$

We initialize $R=6$, $w_1=w_2=0$ and $(b_1,b_2)=(1,0)$. Both variants start with the eighth power alone and use fused Triton kernels.
