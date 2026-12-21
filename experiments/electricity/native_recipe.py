"""Native Gated DeltaNet configurations paired by trainable parameter count."""
# Preserve the reference total key/hidden and value/key ratios. At the largest
# scale a one-head width of 288 would exceed the native chunk kernel's K limit.
SHAPES = {(4, 128): (4, 128, 296), (8, 256): (8, 256, 600), (12, 384): (16, 320, 848)}
FLA = "516143e31fce09925e6c39ac37148444bad176c4"
LOCK = "b8632f438684525b0f012ec5415bb8204e232ff2b177bb45948bf2e28aabdbfc"


def gdn_model(heads, *, shape):
    """Native FLA model settings independent of the JAX recipe builder."""
    depth, width, ff = SHAPES[shape]
    key = 3 * width // (4 * heads)
    return dict(hidden_size=width, num_hidden_layers=depth, num_heads=heads, num_v_heads=None,
                head_dim=key, expand_v=2.0, intermediate_size=ff, vocab_size=1, max_position_embeddings=42,
                tie_word_embeddings=False, initializer_range=0.02, norm_eps=1.e-6, use_gate=True,
                use_short_conv=True, conv_size=4, allow_neg_eigval=False, attn_mode="chunk", attn=None,
                hidden_ratio=4, hidden_act="swish", fuse_norm=True, fuse_swiglu=True,
                fuse_cross_entropy=True, fuse_linear_cross_entropy=False, use_l2warp=False,
                attnres_block_size=None, bos_token_id=None, eos_token_id=None, pad_token_id=None, use_cache=False,
                num_layers=depth, attention_mechanism="gated_deltanet", qk_head_dim=key, value_head_dim=2*key,
                attention_backend="native_fla", initialization="native_fla")


def gdn_recipe(heads, mode, seed, *, shape):
    from experiments.electricity import horizon_ridge, prepare
    from scaffolds.transformer.configs import config_to_dict

    if mode not in ("direct", "residual") or heads not in (1, 2, 4):
        raise ValueError("Unknown GDN comparison")
    model = gdn_model(heads, shape=shape)
    depth, width = model["num_hidden_layers"], model["hidden_size"]
    base = config_to_dict(prepare.neural("exp", "all", seed, .001 if shape == (4, 128) else .0001,
                                          depth=shape[0], width=shape[1], constant_feature=True))
    settings = base["data"]["dataset_config"]
    settings.update(linear_variant="gdn", forecast_mode=mode, comparison_layers=shape[0], comparison_width=shape[1])
    if mode == "residual":
        settings["ridge"] = horizon_ridge.RECIPE.copy()
    train = base["train"]
    name = f"electricity-linear-l{depth}d{width}-gdn-{mode}-h{heads}-s{seed}-split-variance"
    train.update(dtype="bfloat16", wandb_run_name=name)
    optim = base["optim"]
    optim.update(name="AdamW", eps=1e-8, implementation="fused", schedule="cosine",
                 weight_decay_policy="exclude_bias_norm_and_reference_no_weight_decay")
    return dict(implementation="native_fla", reference=dict(fla_commit=FLA, lock_sha256=LOCK),
                data=base["data"], model=model, optim=optim, train=train)
