"""Sweep num_splits / elems_per_lane for one (batch, ctx), FlashInfer as a reference.
Interleaves configs round-robin over several rounds so clock drift hits all equally."""
import argparse
import statistics
import sys, os

import torch

sys.path.insert(0, os.path.dirname(__file__))
from bench_decode import flush_l2, try_flashinfer, warm_up_gpu  # noqa: E402
from flashdecode.ops import choose_split, paged_decode_attention  # noqa: E402
from flashdecode.testing import make_paged_kv, quantize_cache  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, nargs="+", default=[16])
ap.add_argument("--ctx", type=int, nargs="+", default=[2048])
ap.add_argument("--splits", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 16])
ap.add_argument("--epl", type=int, nargs="+", default=[8, 16])
ap.add_argument("--int8", action="store_true")
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--iters", type=int, default=20)
a = ap.parse_args()
Hq, Hkv, D, BS = 16, 8, 128, 16
warm_up_gpu()
for B in a.batch:
    for L in a.ctx:
        k, v, bt, sl = make_paged_kv([L] * B, Hkv, D, BS, torch.float16, "cuda", extra_blocks=0)
        q = torch.randn(B, Hq, D, device="cuda", dtype=torch.float16)
        kw = {}
        if a.int8:
            k, v, ks, vs = quantize_cache(k, v)
            kw = dict(k_scale=ks, v_scale=vs)
        fns = {}
        auto = choose_split(B, Hkv, L, BS, "cuda")
        for e in a.epl:
            for s in a.splits:
                if s > L // BS:
                    continue
                part = -(-L // s)
                part = -(-part // BS) * BS
                fns[f"epl{e}_s{s}"] = (lambda e=e, s=s, part=part: paged_decode_attention(
                    q, k, v, bt, sl, max_seq_len=L, num_splits=-(-L // part), partition_size=part,
                    elems_per_lane=e, **kw))
        fns["auto"] = lambda: paged_decode_attention(q, k, v, bt, sl, max_seq_len=L, **kw)
        if not a.int8:
            for name, tc in (("flashinfer", False), ("flashinfer_tc", True)):
                f = try_flashinfer(q, k, v, bt, [L] * B, BS, use_tensor_cores=tc)
                if f:
                    fns[name] = f
        times = {n: [] for n in fns}
        for n, f in fns.items():
            for _ in range(3):
                f()
        for r in range(a.rounds):
            for n, f in fns.items():
                for _ in range(a.iters):
                    flush_l2()
                    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s0.record(); f(); e0.record(); e0.synchronize()
                    times[n].append(s0.elapsed_time(e0))
        elem = 1 if a.int8 else 2
        nbytes = 2 * B * L * Hkv * (D * elem + (4 if a.int8 else 0))
        print(f"\nB={B} ctx={L} int8={a.int8} auto(splits,part)={auto}")
        res = sorted(((statistics.median(t), n) for n, t in times.items()))
        for ms, n in res:
            print(f"  {n:<14} {ms * 1000:8.1f} us  {nbytes / ms / 1e6:6.1f} GB/s")
        del k, v
        torch.cuda.empty_cache()
