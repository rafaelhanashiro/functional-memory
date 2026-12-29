> [!info] Truncated Power Attention (TPA)
> By default, each head shares one log gain $\gamma_h$ across powers. For each visible key $s\le t$, the scaled score is $z_{ts}=e^{\gamma_h}q_t^\top k_s/\sqrt{d_K}$.
> $$u_{ts}=\left[1+z_{ts}-\max_{j\le t}z_{tj}\right]_+.$$
> The highest score maps to 1. Scores at least one unit below it map to 0. Increasing $\gamma_h$ narrows the range of unscaled scores that contribute.
>
> TPA divides each power $u_t^k=(u_{tj}^k)_{j\le t}$ by its norm over the visible keys before mixing.
> $$p_{ts}=a_1(x_t)\frac{u_{ts}^8}{\lVert u_t^8\rVert}+a_2(x_t)\frac{u_{ts}}{\lVert u_t\rVert}.$$
> For the residual stream $x_t$ after RMSNorm, the coefficients $a_i(x_t)=b_i+w_i^\top x_t/\sqrt d$ can have either sign. The head outputs $o_t=\sum_{s\le t}p_{ts}v_s$.
>
> **Variants**
> - **TPA (L1)** uses $\lVert y\rVert_1=\sum_{j\le t}|y_j|$. Weights sum to $a_1(x_t)+a_2(x_t)$.
> - **TPA (L2)** divides by $\sqrt{\sum_{j\le t}y_j^2+10^{-6}}$ in these runs.
> - **TPA (8 only)** uses L2 and omits the linear term.
> - **TPA (two gains)** learns a separate log gain $\gamma_{k,h}$ for each degree $k$, so each power can have its own cutoff.
>
> **Initialization.** $w_1=w_2=0$ and $(b_1,b_2)=(1,0)$. For example, $\gamma_h(0)=-\ln 4$ scales scores by $1/4$ at initialization. In the two-gain variant, both log gains start at the listed value.

For each model, we show the completed run with the lowest validation PPL across the initial log gains and learning rates tested. Final PPL is from the same run at step 7,570. [Compare configurations](runs-learning-rate.html#softmax-tpa).
