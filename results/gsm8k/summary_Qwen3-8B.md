| model | arm | correct | accuracy | vs baseline | lost / gained | McNemar p | same text |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | flash_attn | 1228/1319 | 93.10% | +0.00 | 0 / 0 | 1.00 | 100% |
| Qwen3-8B | bf16_ours | 1227/1319 | 93.03% | -0.08 | 10 / 9 | 1.00 | 38% |
| Qwen3-8B | int8 | 1222/1319 | 92.65% | -0.45 | 18 / 12 | 0.36 | 29% |
| Qwen3-8B | int8_ksmooth | 1222/1319 | 92.65% | -0.45 | 16 / 10 | 0.33 | 32% |
