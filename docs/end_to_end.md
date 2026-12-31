[← 返回首页](../README.md)

# 端到端：接入 nano-vllm（Qwen3-0.6B，bf16，RTX 4060 Laptop）

## 接入方式

`flashdecode/integrations/nanovllm.py` 用 monkey-patch 替换 nano-vllm 的 decode attention，prefill 仍使用 flash-attn：

- **零拷贝读取 nano-vllm 的 KV 布局**：nano-vllm 的布局是 `[块, 块内位置, KV head, D]`（NHD）。kernel 改为按 stride 寻址，通过 permute 视图直接读取，不复制数据。
- **能被 CUDA Graph 捕获**：`max_seq_len` 固定取 `max_model_len`，捕获时选定的切分配置对之后所有 replay 都有效。
- **INT8 模式**（`kv_dtype="int8"`）：
  - 缓存按 int8 加 fp32 scale 分配，按 nano-vllm 原有的显存预算规则计算块数。
  - 写入 KV 时用一个 Triton kernel 量化，CUDA Graph 填充用的 slot -1 会被跳过。
  - 抢占后重新 prefill 会命中前缀缓存，此时只把用到的块还原成 bf16，再交给 flash-attn。

**数值验证**：在真实配置下（bf16、NHD 布局、块大小 256、Qwen3 的 GQA），两边与 fp32 标准答案的最大误差几乎相同：本 kernel 3.56e-3，flash-attn 3.58e-3。贪心生成会在若干 token 后分叉，这是 bf16 累加顺序不同导致近似并列的 argmax 翻转，属于正常现象。

## 测试方法：同进程 A/B

笔记本 GPU 的频率会在几分钟内变化一倍以上。实测同一配置分两个进程先后运行，flash-attn 的 decode 吞吐从 1198 降到 521 tok/s，代码没有任何变化。所以分进程对比不可信。

`bench_e2e_ab.py` 在同一个进程里为每个后端各捕获一套 CUDA Graph，decode 步轮流使用。为了 INT8 能参与，同时维护 bf16 和 INT8 两份缓存，每一步两份都写入。只统计"同一轮里 batch 大小相同"的相邻步，按配对比值取中位数。负载与 nano-vllm 自带的 bench 相同：256 条请求，输入和输出长度都在 100～1024 token 之间随机。

| decode 后端 | 相对 flash-attn 的单步加速（中位数） | p10 ～ p90 | 配对轮数 |
|---|---|---|---|
| flash-attn（基线） | 1.00× | — | — |
| FlashDecode-KV bf16 | **1.019×** | 0.995 ～ 1.047 | 2065 |
| FlashDecode-KV INT8 | **1.315×** | 1.165 ～ 1.361 | 2065 |

（`results/e2e_ab3.json`。两后端版本单独测得 1.021×，见 `results/e2e_ab.json`，结果一致。）

## 消融：1.32× 来自哪里（`results/ablation/summary.json`）

同一负载、同一进程跑三组，每组只比上一组多改一处。三组都同时写入 BF16 和 INT8 两份缓存，写入开销相同，差别只在 decode 的读取路径。用 3 个随机种子，每轮随机打乱三组的先后顺序，共 6691 组配对。

| 组别 | 相对上一组改了什么 | 单步加速（相对上一组） | 累计 | 3 个种子的累计值 |
|---|---|---|---|---|
| flash-attn + BF16 | 基线 | — | 1.00× | — |
| 自研算子 + BF16 | 只换算子 | **1.02×** | 1.02× | 1.02 / 1.01 / 1.03 |
| 自研算子 + INT8 | 只换 KV 格式 | **1.29×** | **1.32×** | 1.32 / 1.31 / 1.32 |

- **加速几乎全部来自 INT8**。BF16 下两个算子都受显存带宽限制，读的字节数一样，换算子只快约 2%。自研算子的作用是能直接读 INT8 分页缓存，flash-attn 没有这条路径。
- **为什么字节数接近减半，却只快 1.29×**：每个 K 或 V 向量从 256 B 降到 132 B（含 4 B scale），少读 48%。典型的一步共 19,464 个 KV token，少读 1.08 GB；按 Nsight Compute 独立测到的有效读带宽约 245 GB/s 预测，应省 4.4 ms。实测单步中位数从 19.0 ms 降到 14.6 ms，也是省 4.4 ms。同样按这个带宽估算，BF16 单步读 KV 约需 9.1 ms，只占整步约一半（48%）；其余时间花在 MLP、投影、采样和调度上，INT8 不影响它们。
- **这个占比是估算值**：另一种方法（单步时间对 KV 长度做线性拟合）得到 52%～55%，两者接近。
- **K 平滑不影响速度**：种子 0 开启 K 平滑后重跑，INT8 仍为 1.31×（`results/ablation/seed0_ksmooth.json`）。
- 这次运行时桌面程序也在占用 GPU，绝对吞吐（1025 → 1041 → 1337 tok/s）低于上表那次运行（1105 → 1128 → 1445 tok/s），但比值一致。

复现：`python bench/bench_e2e_ab.py --seed 0 --shuffle-arms --dump raw.json && python bench/ablation.py raw.json`

## INT8 的容量收益（分进程，`results/e2e_int8_only.json` 与 `results/e2e_flash_attn_cap.json`）

| | flash-attn + bf16 缓存 | FlashDecode-KV + INT8 缓存 |
|---|---|---|
| KV 缓存容量 | 37,888 token | **73,728 token（1.95×）** |
| 平均 decode batch | 约 31 | 约 53 |
| decode 吞吐 | 1290 tok/s | **2158 tok/s（1.67×）** |
| 端到端输出吞吐 | 1133 tok/s | **1713 tok/s（1.51×）** |

注意：这一组是分两个进程测的，会受降频影响。但两次运行中 flash-attn 的 1290 tok/s 与同进程 A/B 测到的数值（1105～1297）相符，没有明显降频的迹象。1.67× 由两部分组成：单步读取的字节减半（约 1.3×，见上方 A/B），以及容量翻倍后 batch 变大、抢占变少。

**2026-12-06 复测（`results/e2e_rep/`）**：两个后端交替跑 3 轮（fa → int8 → fa → …，每次间隔 60 s），每次运行都是独立进程：

| 轮次 | flash-attn decode | INT8 decode | decode 倍数 | 端到端输出倍数 |
|---|---|---|---|---|
| 1 | 854 tok/s | 1601 tok/s | 1.88× | 1.72× |
| 2 | 1210 tok/s | 1726 tok/s | 1.43× | 1.27× |
| 3 | 1284 tok/s | 1527 tok/s | 1.19× | 1.09× |
| **中位数** | | | **1.43×** | **1.27×** |

INT8 各轮基本稳定（1527～1726），flash-attn 却在 854～1284 之间漂移，说明跨进程的倍数主要受笔记本频率状态影响，上表的 1.67× 处在偏高的一端。所以单步速度以同进程 A/B（1.32×）为准，跨进程只用来说明容量收益（1.95×）；吞吐倍数以 3 轮中位数 1.43× 报告，并给出范围。

## 结论与局限

- bf16 decode 与 flash-attn 基本持平，略快约 2%。这个负载下 attention 已经受显存带宽限制，两个 kernel 都接近上限，bf16 很难再有大幅提升。
- 真正的收益来自 **INT8 KV Cache**：单步快 1.32×，容量 1.95×；跨进程端到端吞吐 3 轮中位数 1.27×（1.09～1.72×，受降频影响大）。
- **还没做**：
  - 前缀缓存密集的负载。INT8 下命中前缀缓存时要先还原成 bf16，有额外开销。
