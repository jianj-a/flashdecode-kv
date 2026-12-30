"""GSM8K accuracy inside nano-vllm: does an INT8 KV cache change the answers?

One process per arm (single cache), greedy decoding, Qwen3 chat template with thinking off, zero-shot.
`bf16_ours` has the same precision as `flash_attn`, so their disagreement is the noise floor of
floating-point order and batching; read the INT8 arms against it.

    python bench/eval_gsm8k.py --model ~/huggingface/Qwen3-4B --data test.parquet --arm flash_attn --out a.json
    python bench/eval_gsm8k.py --compare a.json b.json c.json     # the first file is the baseline
"""

import argparse
import json
import math
import os
import re

ARMS = {"flash_attn": None, "bf16_ours": "auto", "int8": "int8", "int8_ksmooth": "int8"}
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def number(s):
    m = NUM.findall(s)
    return float(m[-1].replace(",", "")) if m else None


def extract(text):
    """Number in the last \\boxed{...}; without one, the last number in the reply."""
    i = text.rfind("\\boxed{")
    if i >= 0:
        depth, j = 1, i + 7
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        inner = re.sub(r"\\text\s*\{[^}]*\}|\^\{?\\circ\}?|\{,\}", lambda m: "," if m.group() == "{,}" else " ", text[i + 7:j - 1])
        frac = re.search(r"\\d?frac\{(\d+)\}\{(\d+)\}", inner)
        if frac:
            return int(frac[1]) / int(frac[2])
        if number(inner) is not None:
            return number(inner)
    return number(text)


def run(args):
    import nanovllm.layers.sampler as sampler_mod

    sampler_mod.Sampler.forward = lambda self, logits, temperatures: logits.argmax(dim=-1)  # exact greedy
    if ARMS[args.arm]:
        from flashdecode.integrations.nanovllm import patch

        assert (args.arm == "int8_ksmooth") == bool(args.k_smooth), "--k-smooth goes with int8_ksmooth only"
        patch(max_model_len=args.max_model_len, kv_dtype=ARMS[args.arm], k_smooth=args.k_smooth)
    import pandas as pd
    from nanovllm import LLM, SamplingParams

    llm = LLM(os.path.expanduser(args.model), max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem)
    df = pd.read_parquet(os.path.expanduser(args.data))
    df = df[: args.limit] if args.limit else df
    ask = "\nPlease reason step by step, and put your final answer within \\boxed{}."
    prompts = [llm.tokenizer.apply_chat_template([{"role": "user", "content": q + ask}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False) for q in df["question"]]
    outs = llm.generate(prompts, SamplingParams(temperature=1.0, max_tokens=args.max_tokens), use_tqdm=False)
    items = []
    for q_ans, o in zip(df["answer"], outs):
        gold, pred = number(q_ans.split("####")[-1]), extract(o["text"])
        items.append(dict(gold=gold, pred=pred, ok=pred is not None and abs(pred - gold) < 1e-4,
                          boxed="\\boxed{" in o["text"], tokens=len(o["token_ids"]), text=o["text"]))
    n = len(items)
    res = dict(model=os.path.basename(os.path.normpath(args.model)), arm=args.arm, n=n,
               accuracy=100 * sum(i["ok"] for i in items) / n, no_box=sum(not i["boxed"] for i in items),
               truncated=sum(i["tokens"] >= args.max_tokens for i in items),
               mean_tokens=sum(i["tokens"] for i in items) / n, items=items)
    print({k: v for k, v in res.items() if k != "items"})
    if args.out:
        json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)


def compare(paths):
    rs = [json.load(open(p, encoding="utf-8")) for p in paths]
    base = rs[0]["items"]
    print("| model | arm | correct | accuracy | vs baseline | lost / gained | McNemar p | same text |\n|---|---|---|---|---|---|---|---|")
    for r in rs:
        assert r["model"] == rs[0]["model"] and [i["gold"] for i in r["items"]] == [i["gold"] for i in base]
        lost = sum(a["ok"] and not b["ok"] for a, b in zip(base, r["items"]))
        gained = sum(b["ok"] and not a["ok"] for a, b in zip(base, r["items"]))
        m = lost + gained
        p = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(lost, gained) + 1)) / 2**m)
        texts = "text" in base[0] and "text" in r["items"][0]  # the committed results leave the replies out
        same = f"{sum(a['text'] == b['text'] for a, b in zip(base, r['items'])) / r['n']:.0%}" if texts else "-"
        ok = sum(i["ok"] for i in r["items"])
        print(f"| {r['model']} | {r['arm']} | {ok}/{r['n']} | {r['accuracy']:.2f}% | {r['accuracy'] - rs[0]['accuracy']:+.2f} | "
              f"{lost} / {gained} | {p:.2f} | {same} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--data", help="GSM8K main test parquet")
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--k-smooth", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs="+")
    args = ap.parse_args()
    compare(args.compare) if args.compare else run(args)
