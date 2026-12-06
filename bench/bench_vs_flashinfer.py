"""Decode attention vs FlashInfer, measured robustly on a GPU whose clocks drift.

Every iteration runs ALL arms back to back in a fixed order (A B C ... A B C ...),
each preceded by an L2 flush, so clock drift hits every arm the same way. The
arm list contains our default fp16 kernel twice ("ours" and "ours_dup"): the
spread between two identical arms is the measurement-noise floor.

    python bench/bench_vs_flashinfer.py --out results/vs_flashinfer.csv
"""
import argparse
import csv
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from bench_decode import flush_l2, try_flashinfer, warm_up_gpu  # noqa: E402
from flashdecode.ops import paged_decode_attention  # noqa: E402
from flashdecode.testing import make_paged_kv, quantize_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16, 32])
ap.add_argument("--ctx", type=int, nargs="+", default=[512, 2048, 8192, 16384])
ap.add_argument("--iters", type=int, default=150)
ap.add_argument("--max-gb", type=float, default=2.2)
ap.add_argument("--out", default=None)
a = ap.parse_args()
Hq, Hkv, D, BS = 16, 8, 128, 16
print(torch.cuda.get_device_name(), f"| Hq={Hq} Hkv={Hkv} D={D} BS={BS} fp16 | iters={a.iters}")
warm_up_gpu()
rows = []
for B in a.batch:
    for L in a.ctx:
        if 2 * B * L * Hkv * D * 2 / 1e9 > a.max_gb:
            continue
        k, v, bt, sl = make_paged_kv([L] * B, Hkv, D, BS, torch.float16, "cuda", extra_blocks=0)
        q = torch.randn(B, Hq, D, device="cuda", dtype=torch.float16)
        kq, vq, ks, vs = quantize_cache(k, v)
        f8q, f8v, f8ks, f8vs = quantize_cache(k, v, "fp8")
        # FlashInfer fp8: per-tensor scale; randn K/V fit e4m3 directly, so cast with scale 1
        k8, v8 = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        ones = torch.ones(k.shape[:-1], device="cuda")
        ours = lambda: paged_decode_attention(q, k, v, bt, sl, max_seq_len=L)
        arms = {
            "flashinfer": try_flashinfer(q, k, v, bt, [L] * B, BS),
            "flashinfer_tc": try_flashinfer(q, k, v, bt, [L] * B, BS, use_tensor_cores=True),
            "ours": ours,
            "ours_dup": ours,
            "ours_int8": lambda: paged_decode_attention(q, kq, vq, bt, sl, max_seq_len=L, k_scale=ks, v_scale=vs),
            "ours_fp8": lambda: paged_decode_attention(q, f8q, f8v, bt, sl, max_seq_len=L, k_scale=f8ks, v_scale=f8vs),
            "flashinfer_fp8": try_flashinfer(q, k8, v8, bt, [L] * B, BS),
        }
        if arms["flashinfer_fp8"] is None:
            del arms["flashinfer_fp8"]
        else:  # same fp8 bytes, scale 1 for us -> outputs must agree
            o8 = paged_decode_attention(q, k8, v8, bt, sl, max_seq_len=L, k_scale=ones, v_scale=ones).float()
            assert (arms["flashinfer_fp8"]().float() - o8).abs().max().item() < 1e-2, "flashinfer_fp8"
        ref = ours().float()
        for n in ("flashinfer", "flashinfer_tc"):
            assert (arms[n]().float() - ref).abs().max().item() < 1e-2, n
        for f in arms.values():
            for _ in range(5):
                f()
        times = {n: [] for n in arms}
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in arms]
        for _ in range(a.iters):
            for (n, f), (s0, e0) in zip(arms.items(), ev):
                flush_l2()
                s0.record(); f(); e0.record()
            torch.cuda.synchronize()
            for n, (s0, e0) in zip(arms, ev):
                times[n].append(s0.elapsed_time(e0))
        med = {n: statistics.median(t) * 1000 for n, t in times.items()}
        fi = min(med["flashinfer"], med["flashinfer_tc"])
        kv_bytes = 2 * B * L * Hkv * D * 2
        noise = abs(med["ours"] / med["ours_dup"] - 1)
        fi8 = med.get("flashinfer_fp8", float("nan"))
        print(f"B={B:<3} L={L:<6} FI {med['flashinfer']:8.1f} FI_tc {med['flashinfer_tc']:8.1f} | ours {med['ours']:8.1f} "
              f"(dup {med['ours_dup']:8.1f}, noise {noise * 100:4.1f}%) ours/bestFI {med['ours'] / fi:.3f} | "
              f"int8 {med['ours_int8']:8.1f} fp8 {med['ours_fp8']:8.1f} FI_fp8 {fi8:8.1f} ours_fp8/FI_fp8 {med['ours_fp8'] / fi8:.3f} | "
              f"bestFI/int8 {fi / med['ours_int8']:.2f}x bestFI/fp8 {fi / med['ours_fp8']:.2f}x")
        rows.append(dict(batch=B, ctx=L, flashinfer_us=med["flashinfer"], flashinfer_tc_us=med["flashinfer_tc"],
                         ours_us=med["ours"], ours_dup_us=med["ours_dup"], ours_int8_us=med["ours_int8"],
                         ours_fp8_us=med["ours_fp8"], flashinfer_fp8_us=fi8,
                         ours_over_best_fi=med["ours"] / fi, best_fi_over_int8=fi / med["ours_int8"],
                         ours_gbps=kv_bytes / med["ours"] / 1e3))
        del k, v, kq, vq, f8q, f8v, k8, v8
        torch.cuda.empty_cache()
if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)
