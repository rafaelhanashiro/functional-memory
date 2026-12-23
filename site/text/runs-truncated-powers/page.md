> [!info] Truncated Power Attention (TPA)
> For $s\le t$, let $z_{ts}=q_t^\top k_s/\sqrt{d_K}$. Each head drops scores at least $R$ below the maximum.
> $$u_{ts}=\left[1+\frac{z_{ts}-\max_{j\le t}z_{tj}}{R}\right]_+.$$
> TPA divides each power $u_t^k=(u_{tj}^k)_{j\le t}$ by its norm over the visible keys before mixing.
> $$p_{ts}=a_1(x_t)\frac{u_{ts}^8}{\lVert u_t^8\rVert}+a_2(x_t)\frac{u_{ts}}{\lVert u_t\rVert}.$$
> For the residual stream $x_t$ after RMSNorm, the coefficients $a_i(x_t)=b_i+w_i^\top x_t/\sqrt d$ can have either sign. The head outputs $o_t=\sum_{s\le t}p_{ts}v_s$.
>
> **Variants**
> - **TPA (L1)** uses $\lVert y\rVert_1=\sum_{j\le t}|y_j|$. Weights sum to $a_1(x_t)+a_2(x_t)$.
> - **TPA (L2)** uses $\lVert y\rVert_2=\sqrt{\sum_{j\le t}y_j^2}$.
> - **TPA (8 only)** uses L2 and omits the linear term.
>
> **Radius.** Either fixed or learned via $R=\operatorname{softplus}(b_R)$.
>
> **Initialization.** $w_1=w_2=0$, $(b_1,b_2)=(1,0)$, and $R=6$ when learned.

For each model and cutoff, we show the completed run with the lowest validation PPL. Final PPL is from the same run at step 7,570. [Compare learning rates](runs-learning-rate.html#softmax-tpa).
