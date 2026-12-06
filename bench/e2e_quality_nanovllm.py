"""End-to-end decode quality inside nano-vllm: greedy continuations of WikiText-2
test prompts, INT8 decode vs bf16 flash-attn decode, with and without K smoothing.

One process, dual KV cache (bf16 + int8 written every step), eager mode, true
argmax sampling. For each arm we decode the same prompts and compare token ids
with the flash_attn arm: position of the first differing token, and how many
continuations are identical. The prefix cache is cleared between arms so no arm
reuses blocks another arm produced.

    python bench/e2e_quality_nanovllm.py --out results/e2e_quality_0.6b.json
    python bench/e2e_quality_nanovllm.py --k-smooth calib/qwen3_0.6B.pt --out results/e2e_quality_0.6b_ks.json
"""

import argparse
import json
import os
import statistics

import pandas as pd
import torch


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    ap.add_argument("--data", default="~/datasets/wikitext2/test.parquet")
    ap.add_argument("--k-smooth", default=None, help="calibration .pt from eval_ppl.py --save-calib")
    ap.add_argument("--num-prompts", type=int, default=128)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--arms", nargs="+", default=["flash_attn", "flashdecode", "flashdecode_int8"])
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    path = os.path.expanduser(args.model)

    import nanovllm.layers.sampler as sampler_mod

    sampler_mod.Sampler.forward = lambda self, logits, temperatures: logits.argmax(dim=-1)  # exact greedy

    import flashdecode.integrations.nanovllm as integ

    kv = "dual3" if "flashdecode_fp8" in args.arms else "dual"
    integ.patch(max_model_len=args.max_model_len, kv_dtype=kv, k_smooth=args.k_smooth)
    from nanovllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    ids = tok("\n\n".join(pd.read_parquet(os.path.expanduser(args.data))["text"])).input_ids
    stride = len(ids) // args.num_prompts
    prompts = [ids[i * stride:i * stride + args.prompt_len] for i in range(args.num_prompts)]

    llm = LLM(path, enforce_eager=True, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem)
    sp = SamplingParams(temperature=1.0, max_tokens=args.gen, ignore_eos=True)  # temperature unused (argmax)
    outs = {}
    for arm in args.arms:
        integ._STATE["active"] = arm
        llm.scheduler.block_manager.hash_to_block_id.clear()
        outs[arm] = [o["token_ids"] for o in llm.generate(prompts, sp, use_tqdm=False)]

    ref = outs[args.arms[0]]
    summary = {}
    for arm in args.arms[1:]:
        d = [first_diff(a, b) for a, b in zip(ref, outs[arm])]
        summary[arm] = dict(identical=sum(x == args.gen for x in d) / len(d),
                            mean_first_diff=statistics.mean(d), median_first_diff=statistics.median(d))
        print(f"{arm:<18} vs {args.arms[0]}: identical {summary[arm]['identical'] * 100:5.1f}%  "
              f"first diff mean {summary[arm]['mean_first_diff']:6.1f}  median {summary[arm]['median_first_diff']}"
              f"  (of {args.gen})")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(dict(model=os.path.basename(os.path.normpath(path)), k_smooth=args.k_smooth,
                           num_prompts=args.num_prompts, prompt_len=args.prompt_len, gen=args.gen,
                           summary=summary, token_ids=outs), f)


if __name__ == "__main__":
    main()
