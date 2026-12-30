| model | arm | correct | accuracy | vs baseline | lost / gained | McNemar p | same text |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | flash_attn | 1218/1319 | 92.34% | +0.00 | 0 / 0 | 1.00 | 100% |
| Qwen3-4B | bf16_ours | 1212/1319 | 91.89% | -0.45 | 21 / 15 | 0.41 | 41% |
| Qwen3-4B | int8 | 1218/1319 | 92.34% | +0.00 | 22 / 22 | 1.00 | 31% |
| Qwen3-4B | int8_ksmooth | 1206/1319 | 91.43% | -0.91 | 29 / 17 | 0.10 | 31% |
