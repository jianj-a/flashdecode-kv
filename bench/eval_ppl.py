"""WikiText-2 perplexity / KL under KV-cache quantization (teacher-forced).

Every layer's post-RoPE K and V are quantized then dequantized before attention,
for *every* token. In real serving, prompt tokens attend over fresh bf16 K/V
during prefill and only decode steps read the quantized cache, so this is a
pessimistic (upper-bound) estimate of the quality loss.

Attention is computed in fp32 for all schemes, including the baseline, which
matches the kernel (it dequantizes into fp32 registers). The int8_tok_head
scheme is bit-for-bit the cache format the kernel reads (see tests).

Schemes (bits, scale granularity, which of K/V, K smoothing):
  none                 bf16 K/V (baseline)
  int8_tok_head        int8, one scale per (token, head)          <- FlashDecode-KV
  int8_k_only/v_only   diagnostics: quantize only K or only V
  int8_tensor          int8, one scale per (layer, chunk) tensor   (coarse, for contrast)
  int8_ksmooth         int8 per (token, head) after K channel smoothing (see below)
  int8_ksmooth_p2      same, factors rounded to powers of two (what nano-vllm folds in)
  fp8_tok_head         float8 e4m3, one scale per (token, head) = amax/448 <- FlashDecode-KV fp8
  fp8_k_only           diagnostic: fp8 on K only
  fp8_noscale          float8 e4m3 direct cast, no scale (vLLM's default k/v_scale = 1.0), saturating
  fp8_ksmooth_p2       fp8_tok_head after power-of-two K smoothing
  int4_tok_head        int4, one scale per (token, head)
  int4_g32             int4, one scale per 32 dims of a (token, head)
  int4_g32_ksmooth     int4_g32 after K channel smoothing

K channel smoothing: Qwen3's post-RoPE keys have a few huge channels (per-token
max/median up to ~200x in layer 0), so a per-token scale rounds most of the
other channels to zero. We calibrate, on WikiText-2 *train*, one factor s per
(layer, channel): the max over tokens and heads of the RoPE pair norm
sqrt(k_i^2 + k_{i+D/2}^2), raised to alpha. Keys are stored as k/s and queries
use q*s, so q.k is unchanged. s is equal within each RoPE pair and shared by all
heads, so it commutes with RoPE and folds into Qwen3's q_norm / k_norm weights:
zero runtime cost and no kernel change.

Besides PPL, reports KL(baseline || scheme) per token and top-1 agreement,
which are more sensitive than PPL to small changes.

    python bench/eval_ppl.py --model ~/huggingface/Qwen3-0.6B --out results/ppl_qwen3_0.6b.json
"""

import argparse
import json
import math
import os
import time

import pandas as pd
import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from flashdecode.ksmooth import factors_from_calib, save_calib

SCHEMES = {  # name: (bits, group, which, smooth)
    "none": None,
    "int8_tok_head": (8, "head", "kv", False),
    "int8_k_only": (8, "head", "k", False),
    "int8_v_only": (8, "head", "v", False),
    "int8_tensor": (8, "tensor", "kv", False),
    "int8_ksmooth": (8, "head", "kv", "exact"),
    "int8_ksmooth_p2": (8, "head", "kv", "p2"),
    "fp8_tok_head": ("fp8", "head", "kv", False),
    "fp8_k_only": ("fp8", "head", "k", False),
    "fp8_noscale": ("fp8", "none", "kv", False),
    "fp8_ksmooth_p2": ("fp8", "head", "kv", "p2"),
    "int4_tok_head": (4, "head", "kv", False),
    "int4_g32": (4, 32, "kv", False),
    "int4_g32_ksmooth": (4, 32, "kv", "exact"),
}
_ACTIVE = {"scheme": "none"}
_SMOOTH = {}  # (variant, layer_idx) -> [D] factor (shared by heads, equal within RoPE pairs)
_CALIB = {}   # layer_idx -> [D/2] running max pair norm


def fake_quant(x: torch.Tensor, bits, group) -> torch.Tensor:
    """Symmetric quantize -> dequantize. x: [B, Hkv, T, D] float32. bits: int or "fp8"."""
    if bits == "fp8":
        if group == "none":
            return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
        return (x / scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    qmax = 2 ** (bits - 1) - 1
    if group == "tensor":
        scale = x.abs().amax().clamp_min(1e-8) / qmax
        return torch.round(x / scale).clamp_(-qmax, qmax) * scale
    D = x.shape[-1]
    g = D if group == "head" else group
    xg = x.reshape(*x.shape[:-1], D // g, g)
    scale = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return (torch.round(xg / scale).clamp_(-qmax, qmax) * scale).reshape(x.shape)


def quant_attention(module, query, key, value, attention_mask, **kwargs):
    q, k, v = query.float(), key.float(), value.float()
    if _ACTIVE["scheme"] == "calib":
        half = k.shape[-1] // 2
        pair = torch.sqrt(k[..., :half] ** 2 + k[..., half:] ** 2).amax(dim=(0, 1, 2))  # [D/2]
        prev = _CALIB.get(module.layer_idx)
        _CALIB[module.layer_idx] = pair if prev is None else torch.maximum(prev, pair)
    cfg = SCHEMES.get(_ACTIVE["scheme"])
    if cfg is not None:
        bits, group, which, smooth = cfg
        if "k" in which:
            if smooth:
                sk = _SMOOTH[smooth, module.layer_idx].to(k.device)
                k = fake_quant(k / sk, bits, group) * sk  # == storing k/s and using q*s
            else:
                k = fake_quant(k, bits, group)
        if "v" in which:
            v = fake_quant(v, bits, group)
    if attention_mask is not None and attention_mask.is_floating_point():
        attention_mask = attention_mask.float()
    out, w = sdpa_attention_forward(module, q, k, v, attention_mask, **kwargs)
    return out.to(query.dtype), w


AttentionInterface.register("fdkv_quant", quant_attention)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="~/huggingface/Qwen3-0.6B")
    ap.add_argument("--data", default="~/datasets/wikitext2/test.parquet")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = all")
    ap.add_argument("--schemes", nargs="+", default=list(SCHEMES))
    ap.add_argument("--slice", type=int, default=256, help="positions per lm_head slice (memory)")
    ap.add_argument("--calib-data", default="~/datasets/wikitext2/train.parquet")
    ap.add_argument("--calib-chunks", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=1.0, help="K smoothing strength")
    ap.add_argument("--save-calib", default=None, help="save K pair-norm calibration (.pt) for nano-vllm")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    path = os.path.expanduser(args.model)
    assert args.schemes[0] == "none", "baseline must come first"

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="fdkv_quant").cuda()
    model.eval()
    text = "\n\n".join(pd.read_parquet(os.path.expanduser(args.data))["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    n_chunks = ids.numel() // args.seq_len
    if args.max_chunks:
        n_chunks = min(n_chunks, args.max_chunks)
    print(f"{os.path.basename(path)}: {ids.numel()} tokens -> {n_chunks} chunks x {args.seq_len}")

    if any(SCHEMES[s] and SCHEMES[s][3] for s in args.schemes):
        ctext = "\n\n".join(pd.read_parquet(os.path.expanduser(args.calib_data))["text"])
        cids = tok(ctext, return_tensors="pt").input_ids[0]
        _ACTIVE["scheme"] = "calib"
        for c in range(args.calib_chunks):
            model.model(input_ids=cids[c * args.seq_len:(c + 1) * args.seq_len].unsqueeze(0).cuda())
        for variant, pow2 in (("exact", False), ("p2", True)):
            for li, f in factors_from_calib(_CALIB, args.alpha, pow2).items():
                _SMOOTH[variant, li] = f.cuda()
        if args.save_calib:
            save_calib(args.save_calib, _CALIB, dict(model=os.path.basename(os.path.normpath(path)),
                       data="wikitext-2 train", chunks=args.calib_chunks, seq_len=args.seq_len))
        r = torch.stack([v.max() / v.min() for (var, _), v in _SMOOTH.items() if var == "exact"])
        print(f"calibrated K smoothing on {args.calib_chunks} train chunks (alpha={args.alpha}); "
              f"per-layer max/min factor: median {r.median():.1f}, max {r.max():.1f}")

    acc = {s: dict(nll=0.0, kl=0.0, top1=0, n=0) for s in args.schemes}
    lm_head = model.get_output_embeddings()
    t0 = time.time()
    for c in range(n_chunks):
        x = ids[c * args.seq_len:(c + 1) * args.seq_len].unsqueeze(0).cuda()
        hidden = {}
        for s in args.schemes:
            _ACTIVE["scheme"] = s
            hidden[s] = model.model(input_ids=x).last_hidden_state[0]  # [T, H]
        target = x[0, 1:]
        T = target.numel()
        for a in range(0, T, args.slice):
            b = min(a + args.slice, T)
            lp_base = torch.log_softmax(lm_head(hidden["none"][a:b]).float(), dim=-1)
            for s in args.schemes:
                lp = lp_base if s == "none" else torch.log_softmax(lm_head(hidden[s][a:b]).float(), dim=-1)
                acc[s]["nll"] += -lp.gather(1, target[a:b, None]).sum().item()
                acc[s]["n"] += b - a
                if s != "none":
                    acc[s]["kl"] += (lp_base.exp() * (lp_base - lp)).sum().item()
                    acc[s]["top1"] += (lp.argmax(-1) == lp_base.argmax(-1)).sum().item()
        if (c + 1) % 20 == 0 or c + 1 == n_chunks:
            ppl = {s: math.exp(acc[s]["nll"] / acc[s]["n"]) for s in args.schemes}
            print(f"  chunk {c + 1}/{n_chunks} ({time.time() - t0:.0f}s) " + "  ".join(f"{s}={p:.3f}" for s, p in ppl.items()))

    base = math.exp(acc["none"]["nll"] / acc["none"]["n"])
    rows = []
    for s in args.schemes:
        n = acc[s]["n"]
        ppl = math.exp(acc[s]["nll"] / n)
        rows.append(dict(scheme=s, ppl=ppl, delta_ppl=ppl - base, rel=(ppl / base - 1) * 100,
                         kl=acc[s]["kl"] / n if s != "none" else 0.0,
                         top1_agree=acc[s]["top1"] / n * 100 if s != "none" else 100.0))
    print(f"\n{'scheme':<16}{'PPL':>9}{'dPPL':>9}{'rel%':>8}{'KL(nats)':>11}{'top1%':>8}")
    for r in rows:
        print(f"{r['scheme']:<16}{r['ppl']:>9.4f}{r['delta_ppl']:>+9.4f}{r['rel']:>+8.2f}{r['kl']:>11.5f}{r['top1_agree']:>8.2f}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(dict(model=os.path.basename(os.path.normpath(path)), dataset="wikitext-2-raw-v1 test",
                       seq_len=args.seq_len, chunks=n_chunks, tokens=acc["none"]["n"], alpha=args.alpha,
                       calib="wikitext-2 train, %d x %d tokens" % (args.calib_chunks, args.seq_len), results=rows),
                  open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
