"""Split the INT8 speedup into its sources, from bench_e2e_ab.py --dump files.

flash-attn bf16 -> our kernel bf16 : effect of the kernel
our kernel bf16 -> our kernel INT8 : effect of the KV format (same kernel, half the bytes)

Every arm writes both caches, so the store cost is the same and only the read
path differs. Ratios are paired per cycle (neighbouring steps, same batch).

    python bench/ablation.py results/ablation/raw_seed*.json --out results/ablation/summary.json
"""

import argparse
import json
import statistics as st

import numpy as np

FA, FD, I8 = "flash_attn", "flashdecode", "flashdecode_int8"


def bytes_per_token(meta):
    """KV bytes read per context token. Dumps made before the shape was recorded are Qwen3-0.6B."""
    L, H, D = (meta.get(k, v) for k, v in (("layers", 28), ("kv_heads", 8), ("head_dim", 128)))
    bf16 = 2 * L * H * 2 * D
    return {FA: bf16, FD: bf16, I8: 2 * L * H * (D + 4)}


def ratios(cycles, a, b):
    r = [c[a][1] / c[b][1] for c in cycles]
    q = st.quantiles(r, n=10)
    return dict(median=st.median(r), p10=q[0], p90=q[-1])


def bucket(bs):  # nano-vllm's CUDA-graph batch sizes; smaller batches are padded up
    return next(b for b in (1, 2, 4, 8) if bs <= b) if bs <= 8 else -(-bs // 16) * 16


def length_cost(cycles, arm):
    """Fit step time = const(bucket) + slope * context tokens, dropping outliers.
    The slope part is the time that grows with the KV length."""
    y = np.array([c[arm][1] * 1e3 for c in cycles])
    x = np.array([c[arm][2] / 1e3 for c in cycles])
    g = np.array([bucket(c[arm][0]) for c in cycles])
    X = np.column_stack([x] + [(g == b).astype(float) for b in np.unique(g)])
    keep = np.ones(len(y), bool)
    for _ in range(20):
        beta = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        e = y - X @ beta
        m = np.median(e[keep])
        new = np.abs(e - m) < 4 * 1.4826 * np.median(np.abs(e[keep] - m))
        if (new == keep).all():
            break
        keep = new
    return dict(ms_per_1k_ctx=float(beta[0]), kept=float(keep.mean()),
                kv_share=float(beta[0] * np.median(x) / np.median(y)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    runs = {f: json.load(open(f)) for f in args.files}
    allc = [c for r in runs.values() for c in r["cycles"]]
    shapes = [bytes_per_token(r["meta"]) for r in runs.values()]
    assert all(s == shapes[0] for s in shapes), "do not pool runs of different models"
    BYTES = shapes[0]
    res = dict(files=args.files, cycles=len(allc), pooled={}, per_run={})
    pairs = {"kernel (fa/fd)": (FA, FD), "kv format (fd/int8)": (FD, I8), "total (fa/int8)": (FA, I8)}
    for name, (a, b) in pairs.items():
        res["pooled"][name] = ratios(allc, a, b)
        res["per_run"][name] = [ratios(r["cycles"], a, b)["median"] for r in runs.values()]
    res["arms"] = {}
    ctx = st.median(c[FA][2] for c in allc)
    for arm in (FA, FD, I8):
        tok, sec = sum(c[arm][0] for c in allc), sum(c[arm][1] for c in allc)
        res["arms"][arm] = dict(tok_per_s=tok / sec, median_step_ms=st.median(c[arm][1] for c in allc) * 1e3,
                                kv_read_gb_per_step=ctx * BYTES[arm] / 1e9, **length_cost(allc, arm))
    res["median_ctx_tokens"] = ctx
    print(json.dumps(res, indent=2))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
