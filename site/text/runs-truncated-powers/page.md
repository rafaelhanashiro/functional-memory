> [!info] Truncated Power Attention (TPA)
> Each head learns a log gain $\gamma_h$. For each visible key $s\le t$, the scaled score is $z_{ts}=e^{\gamma_h}q_t^\top k_s/\sqrt{d_K}$.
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
>
> **Initialization.** $w_1=w_2=0$ and $(b_1,b_2)=(1,0)$. Both powers share one gain by default. In the two-gain models, each term starts at the listed $\gamma_h(0)$ and learns independently.
>
> **Reading earlier runs.** We absorb the old radius into the log gain, $\gamma_h=\gamma_h^{\mathrm{old}}-\ln R_h$. With the original unit QK multiplier, $R_h=4$ gives $\gamma_h(0)=-\ln 4$ and scales scores by $1/4$.

For each model, we show the completed run with the lowest validation PPL across the initial log gains and learning rates tested. Final PPL is from the same run at step 7,570. [Compare configurations](runs-learning-rate.html#softmax-tpa).
