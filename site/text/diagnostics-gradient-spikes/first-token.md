At the first token the head output is $z=wv$, with $w=p(s)$. The terms of $p(s)$ can cancel even though there is only one value vector. Take $\mathrm{RMS}(v)=1$ and omit the learned gain. Then

$$
y=\frac{w}{\sqrt{w^2+\epsilon}}v,\qquad
\frac{\partial y}{\partial w}=\frac{\epsilon}{(w^2+\epsilon)^{3/2}}v.
$$

When $|w|\ll\sqrt{\epsilon}$, the denominator in $y$ is nearly constant. Here $\sqrt{\epsilon}=0.001$, so $y\approx 1000wv$. The output can be tiny while its slope is large. Whether this produces a coefficient-gradient spike also depends on how strongly the loss responds to this head and how much the coefficient changes $w$.
