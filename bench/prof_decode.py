"""Run one decode-attention config a few times, for Nsight Compute.

    ncu --set full -k regex:paged_decode -o prof python bench/prof_decode.py --batch 16 --ctx 2048
"""
import argparse

import torch

from flashdecode.ops import paged_decode_attention
from flashdecode.testing import make_paged_kv, quantize_cache

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--hq", type=int, default=16)
ap.add_argument("--hkv", type=int, default=8)
ap.add_argument("--head-dim", type=int, default=128)
ap.add_argument("--block-size", type=int, default=16)
ap.add_argument("--int8", action="store_true")
ap.add_argument("--iters", type=int, default=3)
ap.add_argument("--flashinfer", action="store_true", help="profile FlashInfer instead")
ap.add_argument("--kw", nargs="*", default=[], help="extra kernel kwargs, e.g. num_splits=4")
a = ap.parse_args()
kw = {k: int(v) for k, v in (x.split("=") for x in a.kw)}

B, L = a.batch, a.ctx
k, v, bt, sl = make_paged_kv([L] * B, a.hkv, a.head_dim, a.block_size, torch.float16, "cuda", extra_blocks=0)
q = torch.randn(B, a.hq, a.head_dim, device="cuda", dtype=torch.float16)
if a.flashinfer:
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from bench_decode import try_flashinfer
    fn = try_flashinfer(q, k, v, bt, [L] * B, a.block_size, use_tensor_cores="tc" in kw)
elif a.int8:
    kq, vq, ks, vs = quantize_cache(k, v)
    fn = lambda: paged_decode_attention(q, kq, vq, bt, sl, max_seq_len=L, k_scale=ks, v_scale=vs, **kw)
else:
    fn = lambda: paged_decode_attention(q, k, v, bt, sl, max_seq_len=L, **kw)
for _ in range(a.iters):
    fn()
torch.cuda.synchronize()
