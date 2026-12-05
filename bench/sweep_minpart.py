"""Interleaved comparison of split-heuristic settings (min_partition, ctas_per_sm) vs FlashInfer."""
import argparse
import statistics
import sys, os

import torch

sys.path.insert(0, os.path.dirname(__file__))
from bench_decode import flush_l2, try_flashinfer, warm_up_gpu  # noqa: E402
from flashdecode.ops import paged_decode_attention  # noqa: E402
from flashdecode.testing import make_paged_kv, quantize_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16, 32])
ap.add_argument("--ctx", type=int, nargs="+", default=[512, 2048, 8192])
ap.add_argument("--settings", nargs="+", default=["256:8", "128:8", "64:8", "128:16", "64:16"])
ap.add_argument("--int8", action="store_true")
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--max-gb", type=float, default=1.2)
a = ap.parse_args()
Hq, Hkv, D, BS = 16, 8, 128, 16
warm_up_gpu()
print("setting = min_partition:ctas_per_sm; cells = us (median), ratio vs flashinfer (<1 = faster)")
for B in a.batch:
    for L in a.ctx:
        if 2 * B * L * Hkv * D * 2 / 1e9 > a.max_gb:
            continue
        k, v, bt, sl = make_paged_kv([L] * B, Hkv, D, BS, torch.float16, "cuda", extra_blocks=0)
        q = torch.randn(B, Hq, D, device="cuda", dtype=torch.float16)
        fns = {"flashinfer": try_flashinfer(q, k, v, bt, [L] * B, BS)}
        kk, vv, kw = k, v, {}
        if a.int8:
            kk, vv, ks, vs = quantize_cache(k, v)
            kw = dict(k_scale=ks, v_scale=vs)
        for st in a.settings:
            mp, cps = map(int, st.split(":"))
            fns[st] = (lambda mp=mp, cps=cps: paged_decode_attention(
                q, kk, vv, bt, sl, max_seq_len=L, min_partition=mp, ctas_per_sm=cps, **kw))
        times = {n: [] for n in fns}
        for f in fns.values():
            for _ in range(3):
                f()
        for r in range(a.rounds):
            for n, f in fns.items():
                for _ in range(a.iters):
                    flush_l2()
                    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s0.record(); f(); e0.record(); e0.synchronize()
                    times[n].append(s0.elapsed_time(e0))
        med = {n: statistics.median(t) * 1000 for n, t in times.items()}
        fi = med["flashinfer"]
        print(f"B={B:<3} L={L:<6} FI {fi:8.1f} | " + "  ".join(f"{s}: {med[s]:8.1f} ({med[s] / fi:.2f})" for s in a.settings))
        del k, v, kk, vv
        torch.cuda.empty_cache()
