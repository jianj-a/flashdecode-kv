"""Will this model fit, and how many KV tokens will each setup hold? Reads config.json and nvidia-smi only.

    python bench/mem_plan.py ~/huggingface/Qwen3-4B --gpu-mem 0.90

An estimate for picking the workload; nano-vllm prints the real cache size at start-up.
"""

import argparse
import glob
import json
import os
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--gpu-mem", type=float, default=0.90)
ap.add_argument("--reserve-gb", type=float, default=1.5, help="prefill peak and CUDA context")
ap.add_argument("--need-dual", type=int, default=0, help="fail if the bf16+int8 cache would hold fewer tokens")
args = ap.parse_args()
path = os.path.expanduser(args.model)
cfg = json.load(open(os.path.join(path, "config.json")))
L, H = cfg["num_hidden_layers"], cfg["num_key_value_heads"]
D = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
weights = sum(os.path.getsize(f) for f in glob.glob(os.path.join(path, "*.safetensors")))
smi = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"], text=True)
total, used = (int(x) * 2**20 for x in smi.splitlines()[0].split(","))
room = total * args.gpu_mem - used - weights - args.reserve_gb * 1e9
bf16, int8 = 2 * L * H * D * 2, 2 * L * H * (D + 4)
print(f"{os.path.basename(os.path.normpath(path))}: weights {weights / 1e9:.1f} GB, "
      f"GPU {total / 1e9:.1f} GB ({used / 1e9:.1f} used), about {room / 1e9:.1f} GB left for KV")
for name, b in (("bf16", bf16), ("int8", int8), ("bf16+int8 (ablation)", bf16 + int8)):
    print(f"  {name:<22}{b / 1024:7.0f} KB/token  ~{max(room, 0) / b:9,.0f} tokens")
if room / (bf16 + int8) < args.need_dual:
    raise SystemExit(f"not enough memory: the ablation needs about {args.need_dual:,} tokens")
