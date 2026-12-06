"""Decode-attention micro-benchmark (one layer, Qwen3-style GQA shapes).

Compares, at each (batch, context length):
  v1_fp16 / v1_int8 : v1 kernel (one token per warp step), automatic split
  v2_fp16 / v2_int8 : v2 kernel (several tokens per warp, 16 B loads)
  torch_sdpa_dense  : PyTorch SDPA on a *contiguous* KV (no paging) - a strong dense baseline
  flashinfer        : FlashInfer paged decode (only if `flashinfer` is installed, Linux)

Reports median latency (CUDA events) and effective DRAM bandwidth.

    python bench/bench_decode.py --batches 1 4 16 --ctx 512 2048 8192 --out results/decode.csv
"""

import argparse
import csv
import os
import statistics

import torch
import torch.nn.functional as F

from flashdecode.ops import paged_decode_attention
from flashdecode.testing import make_paged_kv, quantize_cache


_L2_FLUSH = None


def flush_l2():
    # Overwrite a buffer larger than L2 (RTX 4060 Laptop: 32 MB) so every timed
    # iteration reads the KV cache from DRAM, as it would in a real decode step.
    global _L2_FLUSH
    if _L2_FLUSH is None:
        _L2_FLUSH = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    _L2_FLUSH.zero_()


def warm_up_gpu(seconds=2.0):
    # Laptop GPUs idle at low clocks; keep it busy so the first config is not penalised.
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    while True:
        for _ in range(20):
            a @ a
        e.record()
        e.synchronize()
        if s.elapsed_time(e) > seconds * 1000:
            break


def time_cuda(fn, warmup=10, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        flush_l2()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return statistics.median(times)  # ms


def try_flashinfer(q, k, v, bt, seq_lens, block_size, use_tensor_cores=False):
    """FlashInfer paged decode on the same cache. k/v may be fp16/bf16 or float8_e4m3fn
    (FlashInfer's fp8 KV uses one scale per tensor; we pass none, i.e. scale 1)."""
    try:
        import flashinfer
    except ImportError:
        return None
    B, Hq, D = q.shape
    Hkv = k.shape[1]
    nblk = [(L + block_size - 1) // block_size for L in seq_lens]
    indptr = torch.tensor([0] + list(torch.tensor(nblk).cumsum(0)), dtype=torch.int32, device="cuda")
    indices = torch.cat([bt[b, :n] for b, n in enumerate(nblk)]).int()
    last = torch.tensor([(L - 1) % block_size + 1 for L in seq_lens], dtype=torch.int32, device="cuda")
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    try:
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "HND", use_tensor_cores=use_tensor_cores)  # == our layout
        w.plan(indptr, indices, last, Hq, Hkv, D, block_size, q_data_type=q.dtype, kv_data_type=k.dtype)
        return lambda: w.run(q, (k, v))
    except Exception as ex:  # API differs between versions
        print(f"  [flashinfer skipped: {ex}]")
        return None


def bench_one(B, L, Hq, Hkv, D, block_size, dtype, tune):
    seq_lens = [L] * B
    k, v, bt, sl = make_paged_kv(seq_lens, Hkv, D, block_size, dtype, "cuda", extra_blocks=0)
    q = torch.randn(B, Hq, D, device="cuda", dtype=dtype)
    kq, vq, ks, vs = quantize_cache(k, v)

    elem = torch.finfo(dtype).bits // 8
    kv_bytes = 2 * B * L * Hkv * D * elem
    kv_bytes_int8 = 2 * B * L * Hkv * (D + 4)  # int8 values + fp32 scale per token/head

    # dense contiguous KV for the SDPA baseline: [B, Hkv, L, D]
    nb = (L + block_size - 1) // block_size
    def dense(c):
        x = c[bt[:, :nb].long()]  # [B, nb, Hkv, BS, D]
        return x.permute(0, 2, 1, 3, 4).reshape(B, Hkv, nb * block_size, D)[:, :, :L].contiguous()
    kd, vd = dense(k), dense(v)
    qd = q.unsqueeze(2)  # [B, Hq, 1, D]

    def ours(version, int8, **kw):
        if int8:
            return lambda: paged_decode_attention(q, kq, vq, bt, sl, max_seq_len=L, k_scale=ks, v_scale=vs,
                                                  version=version, **kw)
        return lambda: paged_decode_attention(q, k, v, bt, sl, max_seq_len=L, version=version, **kw)

    kf8, vf8, fs8, fv8 = quantize_cache(k, v, "fp8")
    cases = {
        "v2_fp8": (lambda: paged_decode_attention(q, kf8, vf8, bt, sl, max_seq_len=L, k_scale=fs8, v_scale=fv8, **tune),
                   kv_bytes_int8),
        "v1_fp16": (ours(1, False), kv_bytes),
        "v2_fp16": (ours(2, False, **tune), kv_bytes),
        "v1_int8": (ours(1, True), kv_bytes_int8),
        "v2_int8": (ours(2, True, **tune), kv_bytes_int8),
    }
    try:
        F.scaled_dot_product_attention(qd, kd, vd, enable_gqa=True)
        cases["torch_sdpa_dense"] = (lambda: F.scaled_dot_product_attention(qd, kd, vd, enable_gqa=True), kv_bytes)
    except TypeError:  # torch < 2.5 has no enable_gqa
        pass
    ref = ours(2, False, **tune)()
    for name, tc in (("flashinfer", False), ("flashinfer_tc", True)):
        fi = try_flashinfer(q, k, v, bt, seq_lens, block_size, use_tensor_cores=tc)
        if fi is not None:
            err = (fi().float() - ref.float()).abs().max().item()
            assert err < 1e-2, f"{name} disagrees with ours: max abs err {err}"
            cases[name] = (fi, kv_bytes)

    rows = []
    for name, (fn, nbytes) in cases.items():
        ms = time_cuda(fn)
        rows.append(dict(impl=name, batch=B, ctx=L, ms=ms, gbps=nbytes / ms / 1e6))
    del k, v, kq, vq, kd, vd
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--ctx", type=int, nargs="+", default=[512, 2048, 8192])
    # Qwen3-0.6B / 1.7B: 16 query heads, 8 kv heads, head_dim 128
    ap.add_argument("--hq", type=int, default=16)
    ap.add_argument("--hkv", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--max-gb", type=float, default=2.5, help="skip configs whose KV exceeds this")
    ap.add_argument("--ctas-per-sm", type=int, default=8, help="v2 split heuristic target")
    ap.add_argument("--min-partition", type=int, default=128, help="v2 split heuristic min tokens per split")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    tune = dict(ctas_per_sm=args.ctas_per_sm, min_partition=args.min_partition)

    print(torch.cuda.get_device_name(), f"| Hq={args.hq} Hkv={args.hkv} D={args.head_dim} BS={args.block_size}")
    warm_up_gpu()
    all_rows = []
    for B in args.batches:
        for L in args.ctx:
            gb = 2 * B * L * args.hkv * args.head_dim * 2 / 1e9
            if gb > args.max_gb:
                print(f"skip B={B} L={L} ({gb:.1f} GB KV)")
                continue
            rows = bench_one(B, L, args.hq, args.hkv, args.head_dim, args.block_size, dtype, tune)
            base = next(r["ms"] for r in rows if r["impl"] == "v1_fp16")
            print(f"\nB={B:<3} ctx={L}")
            for r in rows:
                print(f"  {r['impl']:<18} {r['ms'] * 1000:9.1f} us  {r['gbps']:7.1f} GB/s  x{base / r['ms']:.2f} vs v1_fp16")
            all_rows += rows

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
