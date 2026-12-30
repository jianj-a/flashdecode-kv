# 24gb

```
name, driver_version, memory.total [MiB], memory.used [MiB], clocks.max.memory [MHz], power.limit [W]
NVIDIA GeForce RTX 4090, 580.196.07, 24564 MiB, 15 MiB, 10501 MHz, 450.00 W
```
```
torch 2.9.1+cu126 | cuda 12.6 | triton 3.5.1 | transformers 5.27.1 | flash-attn 2.8.3
commit unknown
```

## Accuracy (WikiText-2 test)

| model | scheme | PPL | change | KL | top-1 mismatch |
|---|---|---|---|---|---|
| Qwen3-4B | none | 13.660 | +0.00% | 0.00000 | 0.00% |
| Qwen3-4B | int8_tok_head | 13.675 | +0.11% | 0.00452 | 2.45% |
| Qwen3-4B | int8_ksmooth_p2 | 13.650 | -0.08% | 0.00237 | 1.95% |

298862 tokens, calibration wikitext-2 train, 16 x 2048 tokens

## Step time, paired in one process

Median over all cycles, then the range of the per-seed medians.

| run | KV tokens per step | BF16 step ms | kernel | INT8 | total | cycles |
|---|---|---|---|---|---|---|
| Qwen3-4B_high | 48,910 | 19.5 | 0.96x (0.96-0.97) | 1.19x (1.18-1.20) | 1.14x (1.14-1.14) | 2680 |
| Qwen3-4B_low | 4,774 | 11.4 | 0.99x (0.98-0.99) | 1.02x (1.01-1.03) | 1.01x (1.00-1.01) | 854 |
| Qwen3-8B_low | 2,387 | 18.6 | 0.98x (0.98-0.99) | 1.02x (1.02-1.02) | 1.00x (0.99-1.00) | 729 |

## Capacity and throughput, separate processes

Median (min-max) over repeats.

| metric | BF16 flash-attn | INT8 ours | ratio per repeat |
|---|---|---|---|
| kv_cache_tokens | 86,016 (86,016-86,016) | 166,912 (166,912-166,912) | 1.94 (1.94-1.94) |
| mean_decode_batch | 72 (70-72) | 121 (118-121) | 1.68 (1.67-1.69) |
| max_decode_batch | 124 (124-126) | 242 (236-245) | 1.94 (1.90-1.95) |
| preemptions | 369 (324-398) | 337 (309-344) | 0.91 (0.86-0.95) |
| decode_tok_per_s | 3,179 (3,109-3,189) | 5,103 (5,032-5,133) | 1.61 (1.61-1.62) |
| output_tok_per_s | 2,401 (2,372-2,421) | 3,303 (3,271-3,334) | 1.38 (1.36-1.39) |
