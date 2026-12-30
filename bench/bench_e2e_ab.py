"""In-process A/B of nano-vllm decode: flash-attn vs FlashDecode-KV on the same run.

Laptop GPUs change clocks by >2x within minutes, so comparing two separate
processes is unreliable. Here both backends are captured as CUDA graphs in one
process over the same bf16 KV cache, and decode steps alternate between them.
Neighbouring steps have almost the same batch, context lengths and clocks, so
the per-step ratio is a fair paired comparison.

    python bench/bench_e2e_ab.py --out results/e2e_ab.json
"""

import argparse
import json
import os
import random
import statistics
import time

import torch

from flashdecode.integrations import nanovllm as integ


def capture(runner, backend):
    integ._STATE["active"] = backend
    hf = runner.config.hf_config
    torch.set_default_dtype(hf.dtype)
    torch.set_default_device("cuda")
    runner.capture_cudagraph()
    torch.set_default_device("cpu")
    torch.set_default_dtype(torch.float32)
    return dict(graphs=runner.graphs, graph_vars=runner.graph_vars, graph_bs=runner.graph_bs)


def use(runner, backend, sets):
    integ._STATE["active"] = backend
    for k, v in sets[backend].items():
        setattr(runner, k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B/")
    ap.add_argument("--arms", nargs="+", default=["flash_attn", "flashdecode", "flashdecode_int8"],
                    help="first arm is the baseline")
    ap.add_argument("--num-seqs", type=int, default=256)
    ap.add_argument("--max-input", type=int, default=1024)
    ap.add_argument("--max-output", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k-smooth", default=None, help="fold K smoothing (calib .pt) into the weights")
    ap.add_argument("--shuffle-arms", action="store_true", help="random arm order inside every cycle")
    ap.add_argument("--dump", default=None, help="write per-cycle raw timings (json) for bench/ablation.py")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    arms = args.arms

    kv = "dual3" if "flashdecode_fp8" in arms else ("dual" if "flashdecode_int8" in arms else "auto")
    integ.patch(max_model_len=args.max_model_len, version=2, kv_dtype=kv, k_smooth=args.k_smooth)
    integ._STATE["active"] = arms[0]
    from nanovllm import LLM, SamplingParams

    llm = LLM(os.path.expanduser(args.model), enforce_eager=False, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem)
    runner = llm.model_runner
    sets = {arms[0]: dict(graphs=runner.graphs, graph_vars=runner.graph_vars, graph_bs=runner.graph_bs)}
    for a in arms[1:]:
        sets[a] = capture(runner, a)

    random.seed(args.seed)
    prompts = [[random.randint(0, 10000) for _ in range(random.randint(100, args.max_input))]
               for _ in range(args.num_seqs)]
    sps = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=random.randint(100, args.max_output))
           for _ in range(args.num_seqs)]
    for a in arms:  # warm every arm
        use(runner, a, sets)
        llm.generate(["Benchmark: "], SamplingParams(max_tokens=16), use_tqdm=False)

    for p, sp in zip(prompts, sps):
        llm.add_request(p, sp)
    stats = {a: dict(time=0.0, tokens=0, steps=0) for a in arms}
    cycles = []  # per rotation: {arm: (bs, dt)}
    cur = {}
    i = 0
    order, order_rng = list(arms), random.Random(args.seed + 1)  # separate RNG: the workload stays the same
    while not llm.is_finished():
        a = order[i % len(arms)]
        use(runner, a, sets)
        ctx = sum(len(s) for s in llm.scheduler.running)  # KV tokens read by this decode step
        t = time.perf_counter()
        _, n = llm.step()  # step() ends with .tolist(), i.e. a device sync
        dt = time.perf_counter() - t
        if n < 0:  # decode step
            stats[a]["time"] += dt
            stats[a]["tokens"] += -n
            stats[a]["steps"] += 1
            if i % len(arms) == 0:
                cur = {}
            cur[a] = (-n, dt, ctx)
            i += 1
            if i % len(arms) == 0:
                if len({c[0] for c in cur.values()}) == 1:
                    cycles.append(cur)
                if args.shuffle_arms:
                    order_rng.shuffle(order)

    base = arms[0]
    hf = runner.config.hf_config
    res = dict(
        layers=hf.num_hidden_layers, kv_heads=hf.num_key_value_heads,
        head_dim=getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads), k_smooth=bool(args.k_smooth),
        gpu=torch.cuda.get_device_name(), model=os.path.basename(os.path.normpath(args.model)),
        num_seqs=args.num_seqs, max_input=args.max_input, max_output=args.max_output, arms=arms,
        kv_cache_tokens=runner.config.num_kvcache_blocks * runner.config.kvcache_block_size,
        paired_cycles=len(cycles),
        mean_decode_batch=statistics.mean(c[base][0] for c in cycles),
    )
    for a in arms:
        res[f"{a}_decode_tok_per_s"] = stats[a]["tokens"] / stats[a]["time"]
        if a != base:
            r = [c[base][1] / c[a][1] for c in cycles]
            q = statistics.quantiles(r, n=10)
            res[f"{a}_vs_{base}_speedup"] = dict(median=statistics.median(r), p10=q[0], p90=q[-1])
    print(json.dumps(res, indent=2))
    if args.dump:
        os.makedirs(os.path.dirname(args.dump) or ".", exist_ok=True)
        json.dump(dict(meta=res, seed=args.seed, cycles=cycles), open(args.dump, "w"))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
