# $d_k=4$
- Main observation: attention relied much more on score magnitude (i.e., scores were much higher).
- Higher LR was better (even more so for SoS). This may be due to the model needing to better exploit score scaling when the geometry is needed; higher LR helps reach larger scaling.
- Query had more spikes than SoS, and the latter performed much better


# $d_k=64$
Gradient spikes:
- Query and static had gradient spikes precisely when weights cancelled to produce a 0. The query then supplies most (e.g., 99.9\%) of gradient contribution. However, we didn't see any obvious PPL degradation.

Prefactors:
- For the most part, it seems the best recipe is prefactor(score)*poly(score)
- exp*softplus works well. **Why is that?**

Learning dynamics:
- For static, the model began by increasing odd degree coeff and decreasing even degree coeff. It seems like it is learning to give small weights to negative scores (maybe Taylor just doesn't give enough of a decay).
    - Adding exp(score) to query improved PPL by 0.121.


**Squared poly**
- Single squaring provides most of the gains
- The main benefit comes from $dw^2/dc_j = 2wdw/dc_j = 2ws^j$ which can be small when $w$ is small. Note that exp is even more stable because it doesn't have the $s^j$ term.


**Static and query instabilities:** in the first query of some sequence, $p(s)\approx 0$, so the pre-RMSNorm attention output $z = p(s)\approx 0$. When RMS is really small, the denominator becomes $\approx\epsilon$, so the post-RMS output essentially becomes linear in $z$. In other words, we can get large gradients solely due to scaling.
- When the score is small, this is less significant.


# Some ideas:
- Learning ends up going in the direction of weight cancellation, and this yields gradient spikes. We have to somehow avoid going in this "bad" direction.



# Things to check
- Did worse-performing models see more sign-flips in attention weights? In the sense that if we take the poly at the observed score before and after the gradient update, does the sign flip? If so, does this happen less for the better-performing models?
- If we use $|p(s)|$ for the weight on the first query position, does this help (this wouldn't allow sign flip)?
- When we added/multiplied query by exp, did we see less of the behavior of pushing negative score weights smaller?
- Compare: squaring vs adding two poly vs both.
