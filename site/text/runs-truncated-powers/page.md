> [!info] Truncated Power Attention (TPA)
> For $s\le t$, let $z_{ts}=q_t^\top k_s/\sqrt{d_K}$ be the score. For a given (per-head) radius $R$, let us transform the raw score as follows:
> $$u_{ts}=\left[1+\frac{z_{ts}-\max_{j\le t}z_{tj}}{R}\right]_+$$
> The intuition is that we zero out scores that are at least $R$ below the max. TPA then computes the attention weight as follows:
> $$p_{ts} = a_1(x_t) \frac{u_{ts}^8}{\sqrt{\sum_{j\leq t} u_{tj}^{16}}} + a_2(x_t) \frac{u_{ts}}{\sqrt{\sum_{j\leq t} u_{tj}^2}}$$
> **TPA (L1)** divides each power by its sum over visible keys before mixing. The two denominators become $\sum_{j\le t}u_{tj}^{8}$ and $\sum_{j\le t}u_{tj}$. Because the coefficients are signed, the mixed weights can be negative and sum to $a_1(x_t)+a_2(x_t)$.
>
> Here, $x_t$ is the residual stream after RMSNorm, and we parametrize the coefficients via $a_i(x)=b_i+w_i^\top x/\sqrt d$. The attention output is
> $$o_t=\sum_{s\le t}p_{ts}v_s$$
>
> **Radius.** Either fixed or learned via $R=\operatorname{softplus}(b_R)+\epsilon$.
>
> **Initialization.** $w_1=w_2=0$, $(b_1,b_2)=(1,0)$, and $R=6$ when learned.

The best PPL is the lowest validation perplexity observed during training. Final PPL is measured at step 7,570. [Compare softmax and TPA at the same steps](runs-learning-rate.html#softmax-tpa).
