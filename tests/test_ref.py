"""Validates the PyTorch reference itself against dense SDPA (CPU, no extension needed)."""

import math

import pytest
import torch
import torch.nn.functional as F

from flashdecode import dequantize_kv_int8, paged_decode_ref, quantize_kv_int8
from flashdecode.testing import make_paged_kv


def dense_attention(q, k_cache, v_cache, block_tables, seq_lens):
    B, Hq, D = q.shape
    Hkv, BS = k_cache.shape[1], k_cache.shape[2]
    out = torch.zeros_like(q)
    for b in range(B):
        L = int(seq_lens[b])
        if L == 0:
            continue
        # walk the block table token by token (slow but obviously correct)
        ks, vs = [], []
        for t in range(L):
            blk = int(block_tables[b, t // BS])
            ks.append(k_cache[blk, :, t % BS])
            vs.append(v_cache[blk, :, t % BS])
        k = torch.stack(ks, dim=1).repeat_interleave(Hq // Hkv, dim=0)  # [Hq, L, D]
        v = torch.stack(vs, dim=1).repeat_interleave(Hq // Hkv, dim=0)
        o = F.scaled_dot_product_attention(q[b].unsqueeze(1), k, v, scale=1 / math.sqrt(D))
        out[b] = o.squeeze(1)
    return out


@pytest.mark.parametrize("group", [1, 2, 8])
@pytest.mark.parametrize("block_size", [4, 16])
def test_ref_matches_dense(group, block_size):
    torch.manual_seed(0)
    seq_lens = [1, 5, 37, 0, 64]
    Hkv, D = 2, 32
    k, v, bt, sl = make_paged_kv(seq_lens, Hkv, D, block_size, torch.float32, "cpu")
    q = torch.randn(len(seq_lens), Hkv * group, D)
    ref = paged_decode_ref(q, k, v, bt, sl)
    dense = dense_attention(q, k, v, bt, sl)
    torch.testing.assert_close(ref, dense, atol=1e-5, rtol=1e-5)


def test_int8_roundtrip_error_is_small():
    x = torch.randn(64, 4, 16, 128)
    q, s = quantize_kv_int8(x)
    assert q.dtype == torch.int8 and s.shape == x.shape[:-1]
    err = (dequantize_kv_int8(q, s) - x).abs().max() / x.abs().max()
    assert err < 1 / 127 + 1e-6


def test_ref_with_int8_scales():
    torch.manual_seed(0)
    seq_lens = [33, 70]
    k, v, bt, sl = make_paged_kv(seq_lens, 2, 64, 16, torch.float32, "cpu")
    kq, ks = quantize_kv_int8(k)
    vq, vs = quantize_kv_int8(v)
    q = torch.randn(2, 4, 64)
    out_q = paged_decode_ref(q, kq, vq, bt, sl, k_scale=ks, v_scale=vs)
    out_dq = paged_decode_ref(q, dequantize_kv_int8(kq, ks), dequantize_kv_int8(vq, vs), bt, sl)
    torch.testing.assert_close(out_q, out_dq, atol=1e-5, rtol=1e-5)
