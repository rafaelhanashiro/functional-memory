import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer.attention.weight_margin import Margin, dense_rows, penalty


def test_query_balanced_margin():
    q = k = jnp.zeros((1, 3, 1, 2))
    c = jnp.array([-.1, .12, 0.]).reshape(1, 3, 1, 1)
    delta = jnp.array([.2])
    def loss(c):
        calculator = Margin(((.2,),))
        calculator.add(dense_rows(q, k, c, delta))
        return calculator.mean()
    value, grad = jax.value_and_grad(loss)(c)
    np.testing.assert_allclose(value, (.1**2 + .08**2 + .2**2) / (.4*3))
    np.testing.assert_allclose(grad.flatten(), [.5/3, -.4/3, 0.], atol=1.e-7)
    assert float(penalty(jnp.array(.4), delta[0])) == 0.


@pytest.mark.gpu
@pytest.mark.parametrize("conditioning", ["query", "static"])
def test_native_weight_margin(conditioning):
    from scaffolds.transformer.attention.backends.mosaic.api import margin_attention, query_polynomial_attention
    shape = (1, 2048, 2, 64)
    rng = np.random.default_rng(619)
    q,k,v,dy = (jnp.asarray(rng.normal(0, .5, shape), jnp.bfloat16) for _ in range(4))
    cshape = (*shape[:3], 9) if conditioning == "query" else (2,9)
    c = jnp.asarray(rng.normal(0, .1, cshape), jnp.float32)
    delta = jnp.asarray([.15, .22])
    row_cot = jnp.asarray(rng.normal(size=(1,2,2048)), jnp.float32) / jnp.arange(1,2049)
    def fn(q,k,v,c,native):
        c = jnp.broadcast_to(c, (*shape[:3],9))
        if native:
            return margin_attention(q,k,v,c,delta)
        return query_polynomial_attention(q,k,v,c), dense_rows(q,k,c,delta)
    args = (q,k,v,c)
    def compare(native):
        (y,r), pull = jax.vjp(lambda *xs: fn(*xs, native), *args)
        # Margin gradients alone, including all paths into Q/K and coefficients.
        return y,r,pull((jnp.zeros_like(dy),row_cot)),pull((dy,row_cot))
    a = jax.jit(lambda: compare(True))()
    b = jax.jit(lambda: compare(False))()
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_allclose(a[1], b[1], rtol=2e-4, atol=2e-5)
    for groups in ((a[2],b[2]),(a[3],b[3])):
        for x,y in zip(*groups, strict=True):
            x,y = np.asarray(x,dtype=float),np.asarray(y,dtype=float)
            error = np.linalg.norm(x-y) / max(np.linalg.norm(y),1.e-8)
            assert error < .025, error


@pytest.mark.parametrize("conditioning", ["static", "query"])
def test_training_and_probe(conditioning, tmp_path):
    from flax import nnx
    from scaffolds.transformer.configs import Config, ModelConfig
    from scaffolds.transformer.training.loop import loss_and_grads
    from scaffolds.transformer.training.state import create_state
    from scaffolds.transformer.training.query_dynamics import make_probe, measure_batch
    from scaffolds.transformer.attention.weight_margin import collect
    config = Config()
    config.model = ModelConfig(vocab_size=32, max_seq_len=8, num_layers=2, hidden_size=16, num_heads=2,
                               num_kv_heads=2, qk_head_dim=4, value_head_dim=8, intermediate_size=32,
                               attention_degree=8, attention_normalization=False, attention_coefficients="learned",
                               attention_coefficient_sharing="per_head", attention_coefficient_conditioning=conditioning,
                               attention_coefficient_activation="tanh" if conditioning == "query" else "identity",
                               attention_coefficient_scale="factorial", attention_backend="blocked",
                               attention_output_scaling="head_rms_norm")
    config.train.dtype = "float32"
    config.data.synthetic_vocab_size=32
    config.train.workdir=tmp_path
    rng = jax.random.key(51)
    state=create_state(config,rng)
    b=jax.random.randint(rng,(4,9),0,32)
    thresholds=((2., 3.), (3., 2.))
    plain, base_grad=loss_and_grads(state,b,rng)
    trained, grad=loss_and_grads(state,b,rng,weight_margin=(.5,thresholds))
    def regularizer(params):
        with collect(thresholds) as margin:
            nnx.merge(state.graphdef,params)(b[:,:-1],deterministic=True)
        return margin.mean()
    coord = "query_polynomial_bias" if conditioning == "query" else "polynomial_coefficients"
    expected = jax.grad(regularizer)(state.params)[coord][...]
    assert float(jnp.linalg.norm(expected)) > .01
    np.testing.assert_allclose(trained,plain)
    np.testing.assert_allclose(grad[coord][...]-base_grad[coord][...], .5*expected,atol=2e-6)
    probe=measure_batch(make_probe(state.graphdef,config.model,thresholds),state.params,b)
    inside=probe["inside_margin_fraction_by_position"]
    assert inside.shape == (2,2,2) and np.all((inside>=0)&(inside<=1)) and inside.max()>0
    assert probe["head_rms_floor_fraction_by_position"].shape == inside.shape
