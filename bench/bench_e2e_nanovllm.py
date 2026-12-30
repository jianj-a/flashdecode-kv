"""End-to-end nano-vllm benchmark: flash-attn decode vs FlashDecode-KV decode.

Run each backend in its own process (nano-vllm keeps global distributed state):

    python bench/bench_e2e_nanovllm.py --backend flash_attn  --out results/e2e_flash_attn.json
    python bench/bench_e2e_nanovllm.py --backend flashdecode --out results/e2e_flashdecode.json
    python bench/bench_e2e_nanovllm.py --compare results/e2e_flash_attn.json results/e2e_flashdecode.json

Prefill is identical (flash-attn varlen) in both; decode-step time is reported
separately because that is the only part the kernel changes.
"""

import argparse
import json
import os
import random
import time

import torch


def run(args):
    if args.backend == "flashdecode":
        from flashdecode.integrations.nanovllm import patch

        patch(max_model_len=args.max_model_len, version=args.version, kv_dtype=args.kv_dtype, k_smooth=args.k_smooth)

    from nanovllm import LLM, SamplingParams

    llm = LLM(os.path.expanduser(args.model), enforce_eager=args.eager, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem)

    # ---- correctness probe: near-greedy decoding of fixed prompts
    probe_prompts = [
        "Explain why LLM decoding is memory-bandwidth bound.",
        "写一首关于显卡的五言绝句。",
        "def quicksort(arr):",
        "The capital of France is",
    ]
    greedy = SamplingParams(temperature=1e-5, max_tokens=args.probe_tokens, ignore_eos=True)
    probe = llm.generate(probe_prompts, greedy, use_tqdm=False)

    # ---- throughput: same random workload as nano-vllm's bench.py, scaled by flags
    random.seed(args.seed)
    prompts = [[random.randint(0, 10000) for _ in range(random.randint(100, args.max_input))]
               for _ in range(args.num_seqs)]
    sps = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=random.randint(100, args.max_output))
           for _ in range(args.num_seqs)]
    llm.generate(["Benchmark: "], SamplingParams(max_tokens=8), use_tqdm=False)  # warm-up

    for p, sp in zip(prompts, sps):
        llm.add_request(p, sp)
    preemptions, preempt = 0, llm.scheduler.preempt  # KV ran out: the request is evicted and prefilled again

    def counted_preempt(seq):
        nonlocal preemptions
        preemptions += 1
        preempt(seq)

    llm.scheduler.preempt = counted_preempt
    max_batch = 0
    prefill_t = decode_t = 0.0
    prefill_tok = decode_tok = decode_steps = 0
    t_all = time.perf_counter()
    while not llm.is_finished():
        t = time.perf_counter()
        _, num_tokens = llm.step()  # >0: prefill tokens, <0: decode batch size
        dt = time.perf_counter() - t
        if num_tokens > 0:
            prefill_t += dt
            prefill_tok += num_tokens
        else:
            decode_t += dt
            decode_tok += -num_tokens
            decode_steps += 1
            max_batch = max(max_batch, -num_tokens)
    total_t = time.perf_counter() - t_all
    out_tokens = sum(sp.max_tokens for sp in sps)

    result = dict(
        backend=args.backend + (f"_{args.kv_dtype}" if args.backend == "flashdecode" and args.kv_dtype != "auto" else ""),
        version=args.version if args.backend == "flashdecode" else None,
        kv_cache_tokens=llm.model_runner.config.num_kvcache_blocks * llm.model_runner.config.kvcache_block_size,
        gpu=torch.cuda.get_device_name(),
        model=os.path.basename(os.path.normpath(args.model)),
        num_seqs=args.num_seqs, max_input=args.max_input, max_output=args.max_output,
        cuda_graph=not args.eager,
        total_s=total_t,
        output_tok_per_s=out_tokens / total_t,
        decode_s=decode_t, decode_tokens=decode_tok, decode_steps=decode_steps,
        decode_tok_per_s=decode_tok / decode_t,
        mean_decode_batch=decode_tok / decode_steps, max_decode_batch=max_batch, preemptions=preemptions,
        k_smooth=bool(args.k_smooth), seed=args.seed,
        prefill_s=prefill_t, prefill_tok_per_s=prefill_tok / max(prefill_t, 1e-9),
        probe_token_ids=[o["token_ids"] for o in probe],
        probe_text=[o["text"][:200] for o in probe],
    )
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("probe")}, indent=2, ensure_ascii=False))
    for t in result["probe_text"]:
        print("  >", t.replace("\n", " ")[:120])
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


def compare(a_path, b_path):
    a, b = (json.load(open(p, encoding="utf-8")) for p in (a_path, b_path))
    print(f"{'metric':<22}{a['backend']:>14}{b['backend']:>14}{'ratio':>9}")
    for k in ("output_tok_per_s", "decode_tok_per_s", "prefill_tok_per_s", "total_s", "decode_s", "kv_cache_tokens"):
        if k not in a or k not in b:
            continue
        print(f"{k:<22}{a[k]:>14.1f}{b[k]:>14.1f}{b[k] / a[k]:>9.3f}")
    for i, (x, y) in enumerate(zip(a["probe_token_ids"], b["probe_token_ids"])):
        same = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), len(x))
        print(f"probe {i}: first {same}/{len(x)} greedy tokens identical")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["flash_attn", "flashdecode"])
    ap.add_argument("--version", type=int, default=2)
    ap.add_argument("--kv-dtype", choices=["auto", "int8", "fp8"], default="auto", help="flashdecode only")
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B/")
    ap.add_argument("--num-seqs", type=int, default=256)
    ap.add_argument("--max-input", type=int, default=1024)
    ap.add_argument("--max-output", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--probe-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eager", action="store_true", help="disable CUDA graphs")
    ap.add_argument("--k-smooth", default=None, help="flashdecode only: fold K smoothing (calib .pt)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args)
