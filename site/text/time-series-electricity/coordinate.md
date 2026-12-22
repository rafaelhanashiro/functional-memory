We keep the [constant $1$](#training) in the patch embedding. Without it a flat first patch can give a zero token at initialization, and repeated RMSNorm operations can amplify gradients.

The primary comparison uses every-patch supervision and the same head counts and learning rates as model scaling. Removing the constant caused **10 numerical failures in 54 trials**, all at 6.9M. With the constant, all 54 succeeded.
