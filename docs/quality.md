[← 返回首页](../README.md)

# 质量评估：INT8 KV 对 PPL 的影响（WikiText-2 test，`bench/eval_ppl.py`）

## 方法

- **数据与指标**：WikiText-2 test 全集共 299,078 token，切成 146 段，每段 2048 token，teacher-forcing。指标有三个：PPL、相对 bf16 的逐 token KL、top-1 一致率。KL 和 top-1 比 PPL 更敏感。
- **模拟量化**：每层 RoPE 之后的 K 和 V 先量化、再还原，然后算 attention（统一用 fp32）。所有 token 都量化，比真实部署更悲观——部署时 prefill 阶段读的是未量化的 K/V。
- **与 kernel 等价**：`test_eval_fake_quant_matches_kernel_int8` 验证了模拟量化与 kernel 读真实 INT8 缓存的输出一致，所以这里的结果代表 kernel 的实际行为。

## 发现：误差几乎全部来自 K 的离群通道

Qwen3 RoPE 之后的 K 有少数幅度极大的通道。Qwen3-0.6B 第 0 层"每 token 最大值 / 中位数"达到 219，V 只有约 5。每个 token 只用一个 scale 时，量化步长被这几个离群通道撑大，**大部分 K 元素会被量化成 0**。下表中"只量化 K"和"只量化 V"两行证实了这一点：只量化 V 几乎没有损失，误差都来自 K。

## K 通道平滑（零运行时开销）

- **做法**：在 WikiText-2 **train** 的 16 段上校准，为每层每个通道算一个系数 s，取所有 token 和 head 上 RoPE 通道对范数 `sqrt(k_i² + k_{i+D/2}²)` 的最大值。缓存里存 `k/s`，查询用 `q·s`，点积 q·k 不变。
- **为什么零开销**：s 在 RoPE 的同一对通道上相等、所有 head 共享，所以与 RoPE 可交换，可以直接并入 Qwen3 的 `k_norm` / `q_norm` 权重，kernel 不用改。
- **相关工作**：同样的思路已有先例，不是本项目首创。[QServe](https://arxiv.org/abs/2405.04532) 的 SmoothAttention 就是按通道缩放 K、把系数转给不量化的 query，并让同一对 RoPE 通道共用系数；它又沿用了 [SmoothQuant](https://arxiv.org/abs/2211.10438) 的通道平滑思想。QServe 面向 4 bit KV。本项目针对 Qwen3 的不同点是：Qwen3 在投影和 RoPE 之间有 QK-Norm，系数并入 `q_norm`/`k_norm` 而不是投影权重；并且取 2 的幂，让 bf16 前向按位不变。
- **实际部署时取 2 的幂**：系数取整到 2 的幂后，`q_norm.weight *= s`、`k_norm.weight /= s` 在 bf16 下是精确的，RMSNorm、RoPE 的每一步中间结果也都只差一个精确的 2 的幂倍，所以 **bf16 前向计算按位不变**，只有 INT8 的舍入发生变化。`test_ksmooth_pow2_fold_is_exact` 用 nano-vllm 自己的 RMSNorm 和 RoPE 验证了这一点；取 2 的幂带来的质量损失很小（见下表 "K 平滑（2 的幂）" 一行）。
- **用法**：`python bench/eval_ppl.py --save-calib calib/qwen3_0.6B.pt` 导出校准文件，`patch(..., kv_dtype="int8", k_smooth="calib/qwen3_0.6B.pt")` 在加载权重后、CUDA Graph 捕获前完成并入。

| 方案 | Qwen3-0.6B ΔPPL | KL | top-1 | Qwen3-1.7B ΔPPL | KL | top-1 |
|---|---|---|---|---|---|---|
| bf16（基线 PPL） | 20.966 | — | — | 16.716 | — | — |
| INT8 每 token 每 head（当前 kernel） | +1.79% | 0.0412 | 90.9% | +0.19% | 0.0238 | 94.2% |
| └ 只量化 K | +1.82% | 0.0411 | 90.9% | +0.16% | 0.0237 | 94.2% |
| └ 只量化 V | +0.00% | 0.0013 | 98.1% | +0.02% | 0.0012 | 98.5% |
| INT8 整张量一个 scale | +70.0% | 0.679 | 65.8% | — | — | — |
| **INT8 + K 平滑** | **+0.22%** | **0.0038** | **96.8%** | −0.55%* | **0.0033** | **97.7%** |
| **INT8 + K 平滑（2 的幂，nano-vllm 实际使用）** | **+0.33%** | **0.0047** | **96.5%** | −0.10%* | **0.0038** | **97.5%** |
| INT4 每 token 每 head | 崩溃（PPL 5.3 万） | 8.14 | 3.4% | — | — | — |
| INT4 每 32 维一组 | +779% | 2.49 | 35.3% | +233% | 1.73 | 47.8% |
| INT4 每 32 维一组 + K 平滑 | +13.9% | 0.190 | 79.3% | +8.9% | 0.156 | 84.6% |

![INT8 质量](int8_quality.png)

\* PPL 略低于基线不代表质量更好。以更敏感的 KL（0.0033）和 top-1（97.7%）为准，这一点 PPL 差异属于噪声。

原始数据见 `results/ppl_qwen3_0.6b.json`、`results/ppl_qwen3_1.7b.json`，2 的幂一行见 `results/ppl_p2_qwen3_*.json`。

## 端到端验证：nano-vllm 内的贪心续写（`bench/e2e_quality_nanovllm.py`）

从 WikiText-2 test 均匀取 128 段、每段 512 token 作为 prompt，贪心（argmax）续写 256 token，与 bf16 flash-attn decode 的输出逐 token 比较。同一进程、同一批 prompt，三个 decode 后端轮流跑，每轮之间清空前缀缓存。

| Decode 后端（相对 bf16 flash-attn） | 0.6B 完全一致 | 0.6B 首个分歧位置（均值/中位数） | 1.7B 完全一致 | 1.7B 首个分歧位置（均值/中位数） |
|---|---|---|---|---|
| 本项目 bf16 kernel（浮点舍入噪声下限） | 30.5% | 101.9 / 37.5 | 29.7% | 107.9 / 47.0 |
| INT8 | 9.4% | 38.8 / 16.0 | 1.6% | 27.3 / 16.0 |
| **INT8 + K 平滑（并入权重）** | **17.2%** | **66.2 / 25.0** | **18.0%** | **77.2 / 33.5** |

- **bf16 输出不变**：并入权重前后，flash-attn 和本项目 bf16 kernel 在全部 128 × 256 个 token 上的输出完全相同，端到端证实了并入是精确的。
- **INT8 更接近 bf16**：K 平滑后，首个分歧位置的均值提高到 1.7～2.8 倍。
- **如何解读**：贪心续写只要有一个 token 不同就会一路分叉，所以这个指标很严格。即使两个 bf16 实现之间，也只有约 30% 的续写完全一致，这是浮点累加顺序带来的噪声下限。按首个分歧位置均值算，K 平滑把 INT8 与这个下限的差距缩小了 43%（0.6B）和 62%（1.7B）。
- **运行时开销为零**：只改了两组权重的数值，计算图和 kernel 都没变，所以吞吐不受影响，[端到端吞吐数据](end_to_end.md)仍然适用。

原始数据见 `results/e2e_quality_qwen3_*.json`。

## 结论

- 不加平滑的 INT8 在 PPL 上只增加 0.2%～1.8%，但 KL 和 top-1 表明它确实改变了约 6%～9% 的 top-1 预测。小模型更敏感。
- **K 通道平滑把 0.6B 的 PPL 增幅从 1.79% 降到 0.33%，KL 降到约 1/9**（实际部署的 2 的幂版本；1.7B 的 KL 降到约 1/6），top-1 一致率达到 97%～98%，而且部署时不增加任何计算。已在 nano-vllm 中并入权重，bf16 输出按位不变，INT8 的贪心续写明显更接近 bf16。
- INT4 即使加了分组和平滑，PPL 仍然增加 9%～14%，在这两个模型上还不可用。需要 KIVI 那样对 K 按通道、跨 token 分组量化，或者保留离群通道。
