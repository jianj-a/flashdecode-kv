"""Markdown summary of a scripts/run_24gb.sh output directory.

    python bench/summarize_24gb.py results/24gb
"""

import glob
import json
import os
import statistics as st
import sys

d = sys.argv[1]


def load(pattern):
    return [(f, json.load(open(f))) for f in sorted(glob.glob(os.path.join(d, pattern)))]


def spread(xs):
    return f"{st.median(xs):.2f} ({min(xs):.2f}-{max(xs):.2f})"


print(f"# {os.path.basename(os.path.normpath(d))}\n")
for name in ("gpu.csv", "versions.txt"):
    p = os.path.join(d, name)
    if os.path.exists(p):
        print("```\n" + open(p).read().strip() + "\n```")

print("\n## Accuracy (WikiText-2 test)\n\n| model | scheme | PPL | change | KL | top-1 mismatch |\n|---|---|---|---|---|---|")
for _, r in load("ppl_*.json"):
    for s in r["results"]:
        print(f"| {r['model']} | {s['scheme']} | {s['ppl']:.3f} | {s['rel']:+.2f}% | {s['kl']:.5f} | {100 - s['top1_agree']:.2f}% |")
    print(f"\n{r['tokens']} tokens, calibration {r['calib']}")

print("\n## Step time, paired in one process\n\nMedian over all cycles, then the range of the per-seed medians.\n")
print("| run | KV tokens per step | BF16 step ms | kernel | INT8 | total | cycles |\n|---|---|---|---|---|---|---|")
for f, r in load("ablation_*.json"):
    c = [f"{r['pooled'][k]['median']:.2f}x ({min(r['per_run'][k]):.2f}-{max(r['per_run'][k]):.2f})" for k in r["pooled"]]
    print(f"| {os.path.basename(f)[9:-5]} | {r['median_ctx_tokens']:,.0f} | {r['arms']['flash_attn']['median_step_ms']:.1f} | "
          + " | ".join(c) + f" | {r['cycles']} |")

print("\n## Capacity and throughput, separate processes\n\nMedian (min-max) over repeats.\n")
arms = {a: [r for _, r in load(f"cap_*_{a}_r*.json")] for a in ("flash_attn", "int8")}
if all(arms.values()):
    print("| metric | BF16 flash-attn | INT8 ours | ratio per repeat |\n|---|---|---|---|")
    for k in ("kv_cache_tokens", "mean_decode_batch", "max_decode_batch", "preemptions", "decode_tok_per_s", "output_tok_per_s"):
        a, b = ([r[k] for r in sorted(arms[x], key=lambda r: r["seed"])] for x in ("flash_attn", "int8"))
        ratio = spread([y / x for x, y in zip(a, b)]) if all(a) else "-"
        print(f"| {k} | {st.median(a):,.0f} ({min(a):,.0f}-{max(a):,.0f}) | {st.median(b):,.0f} ({min(b):,.0f}-{max(b):,.0f}) | {ratio} |")
    if max(r["preemptions"] for r in arms["flash_attn"]) == 0:
        print("\nNote: the BF16 cache never filled up, so this load does not test capacity. Raise the number of requests.")
