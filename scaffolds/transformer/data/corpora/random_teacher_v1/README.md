# Fixed-polynomial teacher corpora

The bottom-up study uses nine frozen two-layer, one-head causal language models (`hidden_size = 32`, `qk_head_dim = 4`, `value_head_dim = 32`, SwiGLU width `96`, vocabulary `64`, context `64`, per-head RMSNorm). Within each seed (`11`, `23`, `37`), three teachers share identical embeddings, projections, feed-forward weights, and normalization parameters:

- Fixed linear polynomial `p(s) = s` (`[0, 1, 0, 0, 0]`)
- Fixed concave signed polynomial `p(s) = 1 + s - s^2` (`[1, 1, -1, 0, 0]`)
- Paired exponential control `exp(s)`

Sequences start with a uniformly drawn token, followed by 64 autoregressive draws from the teacher's full 64-way distribution at temperature `0.05`. Each corpus contains 262,144 training sequences (`train_4x`, 16,777,216 predicted tokens across two shards), 512 validation sequences, and 512 test sequences on disjoint random streams. Students of both families use the same saved shards for a given teacher. Every split's manifest records its random seed, coefficient values, teacher parameter digest, and shard checksum; only the compact manifests are versioned under `narrow_l2_fixed/`.

In the Transformer scaffold's locked environment, run from the repository root:

```bash
python -m scaffolds.transformer.data.corpora.random_teacher_v1.build /path/to/datasets/random_teacher_narrow_l2_linear_t005 \
  poly 11 --temperature 0.05 --num-layers 2 --degree 4 --hidden-size 32 --num-heads 1 \
  --qk-head-dim 4 --value-head-dim 32 --intermediate-size 96 --vocab-size 64 \
  --fixed-coefficients 0,1,0,0,0 --full-budget
```

Pass `--fixed-coefficients 1,1,-1,0,0` for the concave signed teacher, or omit `--fixed-coefficients` with family `exp` for the paired exponential control. The generator checks all 64 positions in eight sequences from each split against the scaffold's full forward pass before accepting the corpus. Exact shard reproduction also depends on the sampling runtime and GPU arithmetic. [Narrow fixed-polynomial construction record](narrow_l2_fixed/construction.json) · [Study method and launch commands](../../../../../experiments/bottom_up/README.md#fixed-polynomial-teachers)
