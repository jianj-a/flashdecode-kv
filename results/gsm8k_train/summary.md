| model | arm | correct | accuracy | vs baseline | lost / gained | McNemar p | same text |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | flash_attn | 7014/7473 | 93.86% | +0.00 | 0 / 0 | 1.00 | 100% |
| Qwen3-4B | bf16_ours | 7013/7473 | 93.84% | -0.01 | 58 / 57 | 1.00 | 42% |
| Qwen3-4B | int8 | 7019/7473 | 93.92% | +0.07 | 69 / 74 | 0.74 | 32% |
| Qwen3-4B | int8_ksmooth | 7022/7473 | 93.96% | +0.11 | 65 / 73 | 0.55 | 33% |
| model | arm | correct | accuracy | vs baseline | lost / gained | McNemar p | same text |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | bf16_ours | 7013/7473 | 93.84% | +0.00 | 0 / 0 | 1.00 | 100% |
| Qwen3-4B | int8_ksmooth | 7022/7473 | 93.96% | +0.12 | 60 / 69 | 0.48 | 33% |
| Qwen3-4B | int8 | 7019/7473 | 93.92% | +0.08 | 61 / 67 | 0.66 | 32% |
