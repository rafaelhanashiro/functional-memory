**Embedding.** We then embed each normalized patch as one token of width $d$ using a learned affine map shared across patches and customers.

$$
z_i=W_{\mathrm{in}}
\begin{bmatrix}\tilde p_i\\1\end{bmatrix}
+b_{\mathrm{in}}\in\mathbb R^d
$$

> [!note]- Why append a constant $1$?
> Without the constant, a flat first patch has a zero embedding at initialization. Repeated RMSNorm operations near zero can amplify gradients until they overflow. Appending $1$ adds a randomly initialized offset that keeps the initial embedding nonzero. We measure the effect on [training stability](#stability).

**Forecasts.** At each patch $i=1,\ldots,N$, the model predicts the next $H$ readings:

$$
\begin{aligned}
y_i &= (x_{iP+1},\ldots,x_{iP+H})\in\mathbb R^H
\end{aligned}
$$

We multiply all $H$ outputs by $s_i$ and add $\mu_i$ to each:

$$
\begin{aligned}
\hat y_i &= \mu_i\mathbf{1}_H+s_i f_\theta(z_1,\ldots,z_i)
\end{aligned}
$$

Patch 2 sees hours 1–16 and predicts 17–112. Patch $N$ sees hours 1–336 and predicts 337–432.
