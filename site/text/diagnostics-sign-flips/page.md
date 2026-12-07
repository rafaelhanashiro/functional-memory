At the first token, a head has only one value vector $v$ and its output before RMSNorm is $wv$. Hold $v$ fixed with $\mathrm{RMS}(v)=1$ and omit the learned gain. For $w\gg\sqrt{\epsilon}$,

$$
\mathrm{RMSNorm}(wv)=\frac{w}{\sqrt{w^2+\epsilon}}\,v\approx v,
\qquad
\mathrm{RMSNorm}(-wv)\approx -v.
$$

A weight that crosses zero in one optimizer step can therefore reverse a head’s output even when the global gradient norm is small.
