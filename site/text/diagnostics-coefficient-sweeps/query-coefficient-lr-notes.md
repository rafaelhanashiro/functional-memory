**Clips** shows how many batches needed gradient clipping over updates 501–7,570. Standard clips the joint gradient. Split clips each coefficient update’s gradient and the averaged backbone gradient separately. We count each batch once.

Split E reached **14.3104**, close to default Standard (14.3228) and behind tuned Standard (14.2635). [Saturation and gradient spikes](diagnostics-coefficient-optimization.html#stability)
