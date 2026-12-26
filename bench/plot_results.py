"""Draw the README figures from the JSON/CSV files in results/ (no GPU needed).

    pip install matplotlib && python bench/plot_results.py
"""

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False, "xtick.bottom": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
})


def load(name):
    return json.load(open(os.path.join(ROOT, "results", name)))


def save(fig, name):
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "docs", name), dpi=160, facecolor="white", bbox_inches="tight")


def ablation():
    r = load("ablation/summary.json")
    arms = [("flash_attn", "flash-attn\nBF16"), ("flashdecode", "our kernel\nBF16"), ("flashdecode_int8", "our kernel\nINT8")]
    p = r["pooled"]
    speed = [1.0, p["kernel (fa/fd)"]["median"], p["total (fa/int8)"]["median"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(range(3), speed, width=0.5, color=BLUE)
    for i, s in enumerate(speed):
        ax.text(i, s + 0.02, f"{s:.2f}×", ha="center", va="bottom", fontweight="bold", color=INK)
    ax.text(0.5, 1.17, f"kernel\n×{p['kernel (fa/fd)']['median']:.2f}", ha="center", color=INK2)
    ax.text(1.5, 1.42, f"KV format\n×{p['kv format (fd/int8)']['median']:.2f}", ha="center", color=INK2)
    ax.set_xticks(range(3), [a[1] for a in arms])
    ax.set_ylim(0, 1.62)
    ax.set_ylabel("Decode step speedup (paired median)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_title("Where the end-to-end decode speedup comes from\n")
    ax.text(0, 1.03, f"Qwen3-0.6B in nano-vllm, RTX 4060 Laptop, {r['cycles']} paired cycles",
            transform=ax.transAxes, color=INK2, fontsize=9)
    save(fig, "ablation.png")


def kernel():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "vs_flashinfer.csv")))
            if not (r["batch"] == "32" and r["ctx"] == "16384")]  # that one swapped to host memory
    batches = ["1", "4", "16", "32"]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.2), sharey=True)
    for ax, b in zip(axes, batches):
        rs = [r for r in rows if r["batch"] == b]
        fi = [min(float(r["flashinfer_us"]), float(r["flashinfer_tc_us"])) for r in rs]
        w = 0.36
        for off, key, color, label in ((-w / 2 - .02, "ours_us", BLUE, "our kernel, FP16"),
                                       (w / 2 + .02, "ours_int8_us", ORANGE, "our kernel, INT8")):
            ax.bar([i + off for i in range(len(rs))], [f / float(r[key]) for f, r in zip(fi, rs)], w, color=color, label=label)
        ax.axhline(1, color=INK, linewidth=1)
        ax.set_xticks(range(len(rs)), [r["ctx"] if int(r["ctx"]) < 1024 else f"{int(r['ctx']) // 1024}K" for r in rs])
        ax.set_title(f"batch {b}")
        ax.set_xlabel("KV length")
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    axes[0].set_ylabel("Speedup vs FlashInfer FP16")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, "kernel_vs_flashinfer.png")


def quality():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    data = {m: {x["scheme"]: x for x in load(f"ppl_p2_qwen3_{m}.json")["results"]} for m in ("0.6B", "1.7B")}
    w = 0.32
    for ax, title, f, fmt in ((axes[0], "PPL change (%)", lambda x: x["rel"], "{:+.2f}"),
                              (axes[1], "Top-1 mismatch (%)", lambda x: 100 - x["top1_agree"], "{:.1f}")):
        for off, s, color, label in ((-w / 2 - .02, "int8_tok_head", BLUE, "INT8"),
                                     (w / 2 + .02, "int8_ksmooth_p2", ORANGE, "INT8 + K smoothing")):
            ys = [f(data[m][s]) for m in data]
            ax.bar([i + off for i in range(2)], ys, w, color=color, label=label)
            for i, y in enumerate(ys):
                ax.annotate(fmt.format(y), (i + off, max(y, 0)), xytext=(0, 3), textcoords="offset points",
                            ha="center", color=INK)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xticks(range(2), [f"Qwen3-{m}" for m in data])
        ax.set_title(title)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.margins(y=0.15)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, "int8_quality.png")


if __name__ == "__main__":
    ablation()
    kernel()
    quality()
