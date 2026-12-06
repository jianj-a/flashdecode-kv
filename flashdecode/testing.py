"""Helpers to build randomly-placed paged KV caches for tests and benchmarks."""

import torch

from .quant import quantize_kv


def make_paged_kv(seq_lens, num_kv_heads, head_dim, block_size, dtype, device, extra_blocks=8, seed=0):
    """Allocate a paged cache whose blocks are scattered in random order.

    Returns k_cache, v_cache [NB, Hkv, BS, D], block_tables [B, max_blocks] int32,
    seq_lens int32 tensor.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    nblks = [(L + block_size - 1) // block_size for L in seq_lens]
    num_blocks = sum(nblks) + extra_blocks
    max_blocks = max(max(nblks), 1)

    perm = torch.randperm(num_blocks, generator=g)
    block_tables = torch.zeros(len(seq_lens), max_blocks, dtype=torch.int32)
    cursor = 0
    for b, n in enumerate(nblks):
        block_tables[b, :n] = perm[cursor : cursor + n].to(torch.int32)
        cursor += n

    shape = (num_blocks, num_kv_heads, block_size, head_dim)
    k_cache = torch.randn(shape, generator=g).to(device=device, dtype=dtype)
    v_cache = torch.randn(shape, generator=g).to(device=device, dtype=dtype)
    return (
        k_cache,
        v_cache,
        block_tables.to(device),
        torch.tensor(seq_lens, dtype=torch.int32, device=device),
    )


def quantize_cache(k_cache, v_cache, kind="int8"):
    kq, ks = quantize_kv(k_cache, kind)
    vq, vs = quantize_kv(v_cache, kind)
    return kq, vq, ks, vs
