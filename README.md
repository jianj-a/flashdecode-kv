# FlashDecode-KV

给大模型 decode 阶段写的 CUDA 分页注意力算子，支持 GQA、Split-KV 和 INT8/FP8 KV Cache，已接入 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)，在 Qwen3-0.6B / 4B / 8B 上测过吞吐和精度。

decode 每步只算 1 个新 token，注意力的计算量很小，时间主要花在从显存读 KV Cache。所以这个项目只做两件事：**少读字节**（GQA 组内共享读取、INT8 KV），**把带宽吃满**（Split-KV 让小 batch 也能用满 GPU）。

## 结果

### RTX 4090（24 GB），Qwen3-4B / 8B

高并发、KV 显存不够用的负载。INT8 + K 平滑，对比 flash-attn BF16，3 次重复取中位数。

| 指标 | Qwen3-4B | Qwen3-8B |
|---|---|---|
| KV 容量（token） | 86,016 → 166,912（**1.94×**） | 33,280 → 64,512（**1.94×**） |
| decode 吞吐（tok/s） | 3,179 → 5,103（**1.61×**） | 1,205 → 1,967（**1.66×**） |
| 总输出吞吐（tok/s，含 prefill） | 2,401 → 3,303（1.38×） | 1,003 → 1,466（1.49×） |
| 平均 decode batch | 72 → 121 | 29 → 49 |
| 单步加速（同进程配对） | 1.14× | 1.04× |
| GSM8K（1319 题） | 92.34% → 91.43% | 93.10% → 92.65% |

吞吐提升主要来自**能同时跑更多请求**，不是单步变快。8B 每步大部分时间在读权重，batch 变大后，这部分时间被更多请求分摊。

完整数据：[docs/rtx4090.md](docs/rtx4090.md)

### RTX 4060 Laptop（8 GB），Qwen3-0.6B

| 指标 | 结果 |
|---|---|
| 整模型 decode 单步加速（对比 flash-attn BF16） | **1.32×** = 换算子 1.02× × 换 INT8 1.29× |
| KV 容量 | **1.95×** |
| FP16 算子有效带宽 | 最高 220 GB/s，峰值的 **86%** |
| FP16 算子对 FlashInfer 的延迟比 | 0.96～1.08（15 组配置），基本持平 |
| INT8 的 top-1 不一致率，K 平滑前 → 后 | 9.1% → **3.5%** |
| INT8 的 PPL 增幅，K 平滑前 → 后 | 1.79% → **0.33%** |

![消融实验](docs/ablation.png)

## 实现

<img src="docs/architecture.png" width="480" alt="架构图">

蓝色是本项目加入的部分，灰色沿用 nano-vllm。

- **decode 算子**（[`csrc/paged_decode.cu`](csrc/paged_decode.cu)）：一个 CTA 负责一个（序列，KV head，分段），同时算共享这份 KV 的所有 query head，KV 只读一次。
- **Split-KV**：序列长、batch 小时，把 KV 沿长度切段并行算，再用第二个 kernel 按 logsumexp 加权合并。
- **INT8 KV**：写入时用 Triton 量化，每个 token 的每个 head 一个 scale；算子直接读分页缓存，在寄存器里还原。
- **K 通道平滑**：Qwen3 的 K 有少数幅度极大的通道，会把 INT8 的量化步长撑大。按通道缩放 K、反向缩放 Q，系数取 2 的幂并入 `q_norm`/`k_norm`，推理时没有额外计算。这个思路在 [QServe](https://arxiv.org/abs/2405.04532) 和 [SmoothQuant](https://arxiv.org/abs/2211.10438) 中已有，不是本项目首创；这里针对的是 Qwen3 的 QK-Norm 结构。
- **接入 nano-vllm**（[`flashdecode/integrations/nanovllm.py`](flashdecode/integrations/nanovllm.py)）：替换 decode attention，prefill 仍用 flash-attn，支持 CUDA Graph。

## 运行

8 GB 显存即可，一条命令完成环境安装、编译、测试和消融：

```bash
git clone https://github.com/jianj-a/flashdecode-kv && cd flashdecode-kv && bash scripts/reproduce.sh
```

只编译和测试（WSL2 / Linux，nvcc 版本要与 `torch.version.cuda` 一致）：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install pytest numpy ninja setuptools wheel
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH
pip install -e . --no-build-isolation
python -m pytest tests -q        # 完整环境（含 nano-vllm、Triton）下共 373 项
```

默认编译 `sm_89`（RTX 40 系），其他显卡请设置 `TORCH_CUDA_ARCH_LIST`。4090 实验的脚本、各 benchmark 的用法和版本信息见 [docs/benchmarks.md](docs/benchmarks.md)。

## 局限

- **显存够用、请求很少时没有收益**：4090 上单步只有 1.00～1.01×。
- **加速来自 INT8，不是算子本身**：BF16 下，本算子在 4060 上比 flash-attn 快约 2%，在 4090 上反而慢 1～4%。
- **不能说精度无损**：GSM8K 单个模型上的差异都不显著（p ≥ 0.10），但两个模型合并后低 0.68 个百分点（p = 0.044）；4B 换 7473 题复查时没有重现，8B 没有复查。
- **FP8 比 FlashInfer 的 FP8 慢**，多数配置慢 2%～16%，可能的原因是每个 token 的每个 head 要多读一个 scale。
- INT8 下命中前缀缓存时要先还原成 BF16，没有测过前缀缓存密集的负载。

## 详细文档

| 文档 | 内容 |
|---|---|
| [rtx4090.md](docs/rtx4090.md) | 4B/8B 的容量、吞吐、单步速度、PPL 和 GSM8K |
| [kernel.md](docs/kernel.md) | 算子设计、优化过程、与 FlashInfer 对比、Nsight Compute 分析 |
| [end_to_end.md](docs/end_to_end.md) | nano-vllm 接入、0.6B 消融和容量测试 |
| [quality.md](docs/quality.md) | K 离群通道、通道平滑、PPL / KL / top-1 |
| [fp8.md](docs/fp8.md) | FP8（E4M3）KV Cache 的速度和精度 |
| [benchmarks.md](docs/benchmarks.md) | 测试环境、文件说明和复现命令 |
