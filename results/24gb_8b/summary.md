# 24gb_8b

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
| Qwen3-8B | none | 9.724 | +0.00% | 0.00000 | 0.00% |
| Qwen3-8B | int8_tok_head | 9.701 | -0.23% | 0.00463 | 2.50% |
| Qwen3-8B | int8_ksmooth_p2 | 9.712 | -0.12% | 0.00194 | 1.83% |

298862 tokens, calibration wikitext-2 train, 16 x 2048 tokens

## Step time, paired in one process

Median over all cycles, then the range of the per-seed medians.

| run | KV tokens per step | BF16 step ms | kernel | INT8 | total | cycles |
|---|---|---|---|---|---|---|
| Qwen3-8B_high | 18,640 | 22.4 | 0.98x (0.98-0.98) | 1.07x (1.07-1.07) | 1.04x (1.04-1.04) | 3615 |

## Capacity and throughput, separate processes

Median (min-max) over repeats.

| metric | BF16 flash-attn | INT8 ours | ratio per repeat |
|---|---|---|---|
| kv_cache_tokens | 33,280 (33,280-33,280) | 64,512 (64,512-64,512) | 1.94 (1.94-1.94) |
| mean_decode_batch | 29 (27-30) | 49 (48-53) | 1.76 (1.73-1.78) |
| max_decode_batch | 46 (43-48) | 92 (92-93) | 2.00 (1.94-2.14) |
| preemptions | 196 (186-211) | 177 (166-184) | 0.89 (0.84-0.94) |
| decode_tok_per_s | 1,205 (1,162-1,243) | 1,967 (1,930-2,076) | 1.66 (1.63-1.67) |
| output_tok_per_s | 1,003 (987-1,043) | 1,466 (1,465-1,552) | 1.49 (1.46-1.49) |
