"""PyTorch reference for paged decode attention (the correctness oracle).

Layouts (same as the CUDA kernel):
    q            [B, Hq, D]
    k/v_cache    [num_blocks, Hkv, block_size, D]   (fp16 / bf16 / fp32 / int8 / fp8 e4m3)
    k/v_scale    [num_blocks, Hkv, block_size]      (float32, only for int8 / fp8)
    block_tables [B, max_blocks_per_seq]            (int32, physical block ids)
    seq_lens     [B]                                (int32)
"""

import math

import torch


def _gather_seq(cache, scale, blocks, seq_len):
    # cache[blocks]: [nblk, Hkv, BS, D] -> [Hkv, nblk*BS, D] -> first seq_len tokens
    nblk, hkv, bs, d = cache[blocks].shape
    x = cache[blocks].permute(1, 0, 2, 3).reshape(hkv, nblk * bs, d)[:, :seq_len].float()
    if scale is not None:
        s = scale[blocks].permute(1, 0, 2).reshape(hkv, nblk * bs)[:, :seq_len]
        x = x * s.unsqueeze(-1)
    return x


def paged_decode_ref(q, k_cache, v_cache, block_tables, seq_lens, sm_scale=None, k_scale=None, v_scale=None):
    B, Hq, D = q.shape
    block_size = k_cache.shape[2]
    Hkv = k_cache.shape[1]
    assert Hq % Hkv == 0
    G = Hq // Hkv
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(D)

    out = torch.zeros_like(q)
    for b in range(B):
        L = int(seq_lens[b])
        if L == 0:
            continue
        nblk = (L + block_size - 1) // block_size
        blocks = block_tables[b, :nblk].long()
        k = _gather_seq(k_cache, k_scale, blocks, L)  # [Hkv, L, D]
        v = _gather_seq(v_cache, v_scale, blocks, L)
        qb = q[b].float().view(Hkv, G, D)
        s = torch.einsum("hgd,htd->hgt", qb, k) * sm_scale
        p = torch.softmax(s, dim=-1)
        o = torch.einsum("hgt,htd->hgd", p, v)
        out[b] = o.reshape(Hq, D).to(q.dtype)
    return out
