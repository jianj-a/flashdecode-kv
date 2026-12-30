# FlashDecode-KV

面向 LLM 解码阶段的 **Split-KV 分页 Attention CUDA 算子**，支持 GQA 与 **INT8 KV Cache**，已接入 nano-vllm，在真实 Qwen3 模型上做了端到端吞吐与质量验证。

> 状态：v1/v2 kernel、INT8 与 FP8（E4M3）KV Cache、373 项测试已完成；已接入 nano-vllm，在 Qwen3-0.6B（RTX 4060 Laptop）和 Qwen3-4B/8B（RTX 4090）上做了端到端吞吐测试；用 PPL、KL、top-1 和 GSM8K 评估了 INT8 的质量，并把 K 通道平滑以零开销并入 nano-vllm 的权重（见“质量评估”）。

**RTX 4090，KV 显存不足的高并发负载**（INT8 + K 平滑，相对 flash-attn BF16；3 次重复的中位数）

| 指标 | Qwen3-4B | Qwen3-8B |
|---|---|---|
| 相同显存可缓存的 token 数 | **1.94×** | **1.94×** |
| decode 吞吐 | 3179 → 5103 tok/s（**1.61×**） | 1205 → 1967 tok/s（**1.66×**） |
| 端到端输出吞吐（含 prefill） | 1.38× | 1.49× |
| 高负载下单步加速（同进程配对） | 1.14× | 1.04× |
| GSM8K 准确率 | 92.34% → 91.43% | 93.10% → 92.65% |

吞吐提升主要来自能同时运行更多请求，不是单步变快。显存够用、并发很小时几乎没有加速（1.00～1.01×）。GSM8K 的差异均不显著，见“更大的模型”。

**RTX 4060 Laptop，Qwen3-0.6B**

| 指标 | 结果 |
|---|---|
| 整模型 decode 单步加速（相对 flash-attn BF16） | **1.32×** = 算子 1.02× × INT8 KV 1.29× |
| 相同显存可缓存的 token 数 | **1.95×** |
| INT8 的 PPL 增幅，K 平滑前 → 后 | +1.79% → **+0.33%** |
| INT8 的 top-1 不一致率，K 平滑前 → 后 | 9.1% → **3.5%** |
| FP16 算子有效带宽（峰值 256 GB/s） | 最高 **220 GB/s（86%）**，延迟与 FlashInfer 持平 |

![消融实验](docs/ablation.png)

## 一键复现

```bash
git clone https://github.com/jianj-a/flashdecode-kv && cd flashdecode-kv && bash scripts/reproduce.sh
```

脚本依次完成：建虚拟环境、安装固定版本的 nano-vllm（`bb823b3`）、编译 CUDA 扩展、下载模型、跑测试、跑三组消融、重画本页的图。新结果写到 `results/repro/`，不覆盖仓库里的数据。加 `--with-ppl` 会再跑 WikiText-2 的 PPL 评估。下载慢时先执行 `export HF_ENDPOINT=https://hf-mirror.com PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple`。

### 测试环境

| 项目 | 版本 |
|---|---|
| GPU | RTX 4060 Laptop，8 GB，显存带宽峰值 256 GB/s |
| 系统 | Windows 11 + WSL2 Ubuntu，驱动 566.26 |
| CUDA / Python | 12.6 / 3.12 |
| PyTorch / Triton | 2.9.1+cu126 / 3.5.1 |
| flash-attn / FlashInfer | 2.8.3 / 0.7.6 |
| 推理引擎 / 模型 | nano-vllm 0.2.0（`bb823b3`）/ Qwen3-0.6B、1.7B |

以上是默认环境。Qwen3-4B/8B 的结果在租用的 RTX 4090（24 GB，驱动 580.196.07，Linux）上测得，PyTorch、Triton、flash-attn 版本相同。除“更大的模型”一节外，本页数据都来自 RTX 4060 Laptop。

## 架构

<img src="docs/architecture.png" width="480" alt="架构图">

蓝色是本项目加入的部分：写入时量化、量化 KV Cache、decode 算子和 K 平滑。灰色沿用 nano-vllm。

## 为什么做这个

解码阶段每步只有 1 个 query token，Attention 的计算量很小，瓶颈是**从显存读 KV Cache**（memory-bound）。因此优化目标是：

1. **少读字节**：GQA 下同一个 KV head 只读一次；INT8 KV 让读取量减半。
2. **把带宽吃满**：batch 小、上下文长时，`B × Hkv` 个 CTA 填不满 GPU，需要沿序列维度切分（Split-KV / Flash-Decoding）。

## 目录

```
csrc/paged_decode.cu    Split-KV kernel + 合并 kernel + host 分发
csrc/bindings.cpp       PyTorch 扩展绑定
flashdecode/ref.py      PyTorch 参考实现（正确性基准）
flashdecode/quant.py    INT8 对称量化（每 token 每 head 一个 scale）
flashdecode/ops.py      Python 接口 + split 启发式
flashdecode/ksmooth.py  K 通道平滑：由校准结果计算系数，并入 Qwen3 的 q_norm/k_norm
flashdecode/integrations/nanovllm.py  nano-vllm 接入（decode 替换、INT8 缓存分配与量化写入、K 平滑并入）
tests/                  test_ref.py（CPU 可跑）/ test_kernel.py（CUDA）
bench/bench_decode.py   与 SDPA（及可选的 FlashInfer）对比的 micro-benchmark
bench/bench_vs_flashinfer.py  与 FlashInfer 的抗噪对比（逐次交替 + 相同配置噪声对照）
bench/sweep_split.py / sweep_minpart.py  Split 数、EPL、最小分段的扫参
bench/prof_decode.py    给 Nsight Compute 用的单配置运行脚本
bench/ncu_ab.sh         锁频下的 A/B：10 次迭代中位数、全部 decode kernel 总时间
bench/bench_e2e_ab.py   nano-vllm 同进程多后端 A/B（decode 步轮换）
bench/ablation.py       由 A/B 原始数据拆解加速来源
bench/plot_results.py   由 results/ 重画 README 的图
scripts/reproduce.sh    一键复现（8 GB 显存）
scripts/run_24gb.sh     24 GB 显卡：4B 精度、消融、容量，8B 小并发
scripts/run_24gb_more.sh  24 GB 显卡：8B 精度、高负载、容量，以及 GSM8K
bench/eval_gsm8k.py     nano-vllm 内的 GSM8K 准确率，含配对检验
bench/summarize_24gb.py 汇总 24 GB 显卡的结果
bench/bench_e2e_nanovllm.py  nano-vllm 单后端端到端测试
bench/eval_ppl.py       WikiText-2 PPL / KL 评估（多种 KV 量化方案 + K 通道平滑），并导出校准文件
bench/e2e_quality_nanovllm.py  nano-vllm 内的端到端质量：贪心续写与 bf16 flash-attn 的一致性
calib/                  Qwen3-0.6B/1.7B 的 K 平滑校准文件（WikiText-2 train）
```

## 设计取舍

| 点 | 做法 | 原因 / 代价 |
|---|---|---|
| KV 布局 | `[num_blocks, Hkv, block_size, D]`（与 FlashInfer `HND` 相同） | 一个 (block, head) 的 KV 连续存放，warp 读取合并访存 |
| 线程映射 v1 | 1 个 CTA = (序列, KV head, split)，4 个 warp 轮流处理 token，每个 lane 负责 D/32 维 | 实现简单；代价是每个 token 要做 GROUP 次整 warp 归约（5 次 shuffle），每个 lane 每次只读 8 B（INT8 只有 4 B） |
| 线程映射 v2 | 每个 token 交给 TPT = D/EPL 个 lane 组成的子组，一个 warp 每步处理 32/TPT 个 token；每次读 16 B；结束时用蝶形 shuffle 合并各子组的 softmax 状态 | 归约只需 log2(TPT) 次 shuffle，且由多个 token 分摊；在途字节数更多。代价是寄存器占用更高（q 和 acc 共 2·GROUP·EPL 个 float），所以 GROUP>2 时 EPL 取 8 |
| GQA | 一个 CTA 同时算共享该 KV head 的全部 GROUP 个 query head | K/V 只从显存读一次，读取量降为 1/GROUP |
| Softmax | online softmax，q 预乘 `scale·log2(e)`，用 `exp2f` | 单趟扫描，不存中间分数 |
| Split-KV | 每个 split 输出 `(o, lse)`，第二个 kernel 按 lse 加权合并；目标是让 CTA 数达到 SM 数的 8 倍，且每段不少于 128 个 token | 填满 SM，同时提高在途访存量；代价是一次额外 launch 和 partial 写回。目标值 8 是扫参得到的（见下文） |
| 不同步 | `max_seq_len` 由调用方传入，算子内部不做 `.item()` | 能被 CUDA Graph 捕获 |
| INT8 KV | 对称量化，每 (token, head) 一个 fp32 scale，加载后在寄存器里反量化 | 显存读取约减半；精度损失用测试量化 |

## 构建

推荐在 WSL2（Ubuntu）里构建：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126   # 国内可用阿里云镜像
pip install pytest numpy ninja setuptools wheel
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH      # nvcc 版本需与 torch.version.cuda 一致
pip install -e . --no-build-isolation
```

Windows 原生构建需要 CUDA Toolkit 12.x 和 VS 2022 Build Tools，并在 "x64 Native Tools Command Prompt" 中执行。默认编译 `sm_89`（RTX 40 系），其他显卡请设置 `TORCH_CUDA_ARCH_LIST`。

## 测试与 Benchmark

```powershell
python -m pytest tests -q
```

```powershell
python bench/bench_decode.py --batches 1 4 16 --ctx 2048 8192 16384 --out results/decode_v2.csv
```

```bash
python bench/bench_vs_flashinfer.py --out results/vs_flashinfer.csv   # 与 FlashInfer 对比（逐次交替 + 噪声对照）
```

默认形状对应 Qwen3-0.6B/1.7B：16 个 query head、8 个 KV head、head_dim 128。FlashInfer 只在 Linux 可装（`pip install flashinfer-python`），Windows 上会自动跳过。

## 结果（RTX 4060 Laptop，WSL2，CUDA 12.6，PyTorch 2.9.1）

**正确性**：`pytest tests` 全部 373 项通过（FP8 加入前为 328 项）。覆盖 v1 和 v2（EPL=8/16）× fp16/bf16 × head_dim 64/128 × GQA 1/2/4/8 × 块大小 16/32 × 切分数 1/3/自动，外加 INT8 和边界情况。INT8 KV 相对 fp16 参考实现的最大绝对误差为 1.3e-2（fp16）/ 1.6e-2（bf16）；FP8 为 7.8e-2～1.15e-1（E4M3 只有 3 位尾数，单个元素的误差比 INT8 大，但对离群值更友好，见“FP8 KV Cache”）。

**测试方法**：单层，Qwen3 形状（Hq=16, Hkv=8, D=128, block=16）。每轮测量前清空 L2（32 MB），正式测之前先满载 2 秒让 GPU 升频，取 100 次中位数，单位 µs。SDPA dense 是 PyTorch SDPA 在**连续、不分页**的 KV 上运行，是一个偏强的基线。笔记本 GPU 无法锁频，同一配置在不同时间测量会有约 ±10% 的波动，**只在同一次运行内比较**。

### v2 结果（`results/decode_v2.csv`，Split 目标为 8×SM，最小分段 256 时测得）

| batch | ctx | v1 fp16 | **v2 fp16** | v1 INT8 | **v2 INT8** | SDPA dense |
|---|---|---|---|---|---|---|
| 1 | 2048 | 81.9 | 59.4 | 59.4 | **38.9** | 61.4 |
| 1 | 8192 | 201.3 | 200.7 | 120.8 | **112.6** | 203.8 |
| 1 | 16384 | 380.9 | 380.9 | 230.4 | **209.9** | 388.1 |
| 4 | 8192 | 667.6 | 664.1 | 439.3 | **393.2** | 674.8 |
| 4 | 16384 | 1228.3 | 1218.1 | 880.1 | **710.7** | 1386.0 |
| 16 | 2048 | 791.6 | 654.3 | 521.2 | **401.4** | 1061.9 |
| 16 | 8192 | 3910.7 | 3326.5 | 2881.0 | **1637.9** | 4767.7 |
| 16 | 16384 | 7827.5 | 6711.3 | 4954.6 | **3669.5** | 9695.2 |

### 优化过程与归因（v1 → v2）

v1 的初版测量（`results/decode_fp16.csv`，Split 目标为 2×SM）显示：小 batch 比 SDPA 慢 16～30%，INT8 只快 1.06～1.6×。v2 的改动分成两部分，分别测量：

1. **Split 目标从 2×SM 调到 8×SM**（对 v1 和 v2 都生效）。在 batch 1/4、ctx 8K/16K 上扫描了 2/4/8/16 和 min_partition 128/256。fp16 小 batch 的差距**几乎全部来自这一项**：v1 在 B=1、ctx 8K 时从 261 µs 降到 201 µs，与 SDPA dense 持平。说明 v1 小 batch 的瓶颈是**在途访存量不够**——CTA 太少，而不是 kernel 内部的计算。
2. **v2 kernel（子组多 token 并行 + 16 B 加载）**：在 grid 已经填满的场景下起作用。
   - INT8：B=16、ctx 8K 时从 2881 µs 降到 1638 µs（**1.76×**），有效带宽从 96 GB/s 升到 169 GB/s。v1 的 INT8 每个 lane 只读 4 B，同时每个 token 还要做 5 次 shuffle，瓶颈在指令和延迟。
   - fp16：B=16 时快 1.17～1.21×；B=1/4 时与 v1 持平（已经受带宽限制）。

### 结论

- **fp16**：小 batch（B=1/4，ctx ≤ 8K）与 dense SDPA 持平（1.00～1.03×），并且是在**分页、非连续**的 KV 上做到的；B=4、ctx 16K 时快 1.14×；B=16 时快 **1.4～1.6×**。最高有效带宽为 220 GB/s，约为峰值 256 GB/s 的 86%。
- **INT8 v2**：相对自家 fp16 v2 快 1.5～2.0×，接近 KV 字节数减半的理论上限；相对 SDPA dense 快 **1.6～2.9×**。
- **B=16、长上下文的带宽下降**：B=16、ctx ≥ 8K 时 fp16 有效带宽约 180 GB/s，低于 B=4/32 时的 205～220 GB/s。下文与 FlashInfer 的对比中，**FlashInfer 在同样配置下也只有约 180 GB/s**；在 Nsight Compute 锁定基础频率的测量中，两者都达到 DRAM 峰值的 97%（见“Nsight Compute 分析”）。所以这不是 kernel 的问题，而是长时间连续测量时笔记本的频率/功耗行为。

### 与 FlashInfer 对比（`results/vs_flashinfer.csv`，FlashInfer 0.7.6）

**测量方法**：笔记本 GPU 无法锁频，频率在秒级漂移。最初按配置顺序测量时（`results/decode_vs_flashinfer.csv`），FlashInfer 在 B=16、ctx 2K 时"领先 17%"；改为交替测量后，这个差距消失了。为此专门写了 `bench/bench_vs_flashinfer.py`：
- **逐次交替**：每次迭代按固定顺序把所有实现各跑一次（A B C … A B C …），每次之前都清空 L2，150 次取中位数。频率漂移对所有实现的影响相同。
- **噪声对照**：同一个配置故意放两份（`ours` 与 `ours_dup`）。两者的差距就是这次测量的噪声下限，比这个差距小的差异不下结论。
- **正确性**：每个配置先确认 FlashInfer 的输出与本项目一致（最大误差 < 1e-2）。FlashInfer 两种模式都测了：CUDA core 和 tensor core（`use_tensor_cores=True`），取其中更快的一个作为基线。

| batch | ctx | FlashInfer（较快模式）µs | 本项目 fp16 µs | 比值 | 噪声对照 | 本项目 INT8 µs | INT8 相对 FlashInfer |
|---|---|---|---|---|---|---|---|
| 1 | 512 | 26.6 | 25.6 | 0.96 | 4.2% | 22.5 | 1.18× |
| 1 | 2048 | 60.4 | 61.3 | 1.01 | 1.5% | 45.1 | 1.34× |
| 1 | 8192 | 201.7 | 201.7 | 1.00 | 0.0% | 113.7 | 1.77× |
| 1 | 16384 | 379.9 | 380.9 | 1.00 | 0.0% | 212.0 | 1.79× |
| 4 | 512 | 59.4 | 60.4 | 1.02 | 0.0% | 44.0 | 1.35× |
| 4 | 2048 | 201.7 | 201.8 | 1.00 | 0.0% | 113.7 | 1.77× |
| 4 | 8192 | 649.2 | 652.3 | 1.00 | 0.0% | 394.3 | 1.65× |
| 4 | 16384 | 1227.8 | 1223.7 | 1.00 | 1.0% | 743.4 | 1.65× |
| 16 | 512 | 198.7 | 202.8 | 1.02 | 0.0% | 118.8 | 1.67× |
| 16 | 2048 | 686.6 | 738.8 | 1.08 | 7.8% | 421.9 | 1.63× |
| 16 | 8192 | 2913.8 | 2962.9 | 1.02 | 0.5% | 1469.4 | 1.98× |
| 16 | 16384 | 5686.8 | 6021.1 | 1.06 | 2.9% | 3668.5 | 1.55× |
| 32 | 512 | 375.8 | 376.4 | 1.00 | 0.0% | 213.0 | 1.76× |
| 32 | 2048 | 1378.8 | 1373.7 | 1.00 | 0.3% | 790.5 | 1.74× |
| 32 | 8192 | 5454.3 | 5674.5 | 1.04 | 3.9% | 3085.8 | 1.77× |

（B=32、ctx 16K 一行未列入：这个配置同时放了 fp16 与 INT8 两份 KV，超出 8 GB 显存，WDDM 把部分显存换到了系统内存，INT8 的数据无效。原始记录保留在 CSV 中。）

![与 FlashInfer 对比](docs/kernel_vs_flashinfer.png)

- **fp16 与 FlashInfer 持平**：15 个配置的比值在 0.96～1.08 之间。偏离 1 较多的几个配置，噪声对照本身也有 3～8% 的波动，所以没有可以确认的差距。
- **INT8 比 FlashInfer fp16 快 1.2～2.0×**。这个倍数只说明"KV 字节数减半"带来的收益；与 FlashInfer 自己的 FP8 KV 的对比见“FP8 KV Cache”。
- **Split 启发式修正**：B=1、ctx 512 时原来每段至少 256 token，只切 2 段，比 FlashInfer 慢 21%；把最小分段降到 128 后，比值变成 0.96。其他配置都在噪声范围内，没有变化。

### Nsight Compute 分析（锁定基础频率）

WSL2 下需要先在 NVIDIA 控制面板中“允许所有用户访问 GPU 性能计数器”。`bench/prof_decode.py` 单独运行一个配置，`bench/ncu_ab.sh` 在 Nsight Compute 默认的锁频（SM 1.54 GHz、显存 8 GHz）下取 10 次迭代的中位数，统计所有 decode kernel（本项目为 split + combine 两个 kernel）的总时间。

**即使锁了频，单次测量仍有离群值**：同一配置相邻两次可以差 2 倍（Windows 驱动、桌面显示也在使用显存带宽），所以必须取中位数。第一次扫参时每个配置只采样一次，得出“split 从 2 增加到 3～6 可以快 10%”，用中位数复测后发现是噪声。

| 配置 | FlashInfer µs | 本项目 µs | 比值 | 本项目 DRAM 利用率 | 寄存器 / 理论 occupancy | waves |
|---|---|---|---|---|---|---|
| B=16, ctx 2K | 542.8 | 550.3 | 1.01 | 96.2% | 115 / 33% | 2.67 |
| B=32, ctx 2K | 1132.0 | 1126.1 | 0.99 | 97.1% | 115 / 33% | 2.67 |
| B=16, ctx 8K | 2218.3 | 2213.4 | 1.00 | 97.2% | 115 / 33% | 2.67 |
| B=4, ctx 16K | — | — | — | 97.0% | 115 / 33% | 2.00 |

（DRAM 利用率与 B=4 一行来自单次采样的完整指标测量，计时列为 10 次中位数。FlashInfer 每线程 56 个寄存器，理论 occupancy 44%～66%，DRAM 利用率同样是 97%。）

**结论**
- **已到硬件上限**：大配置下 DRAM 利用率 96～97%，有效读带宽约 245 GB/s（峰值 256 GB/s）。kernel 本身已经没有优化空间。
- **occupancy 低不是问题**：寄存器把 occupancy 限制在 33%（每 SM 4 个 CTA、16 个 warp），warp 有约 78% 的时间在等访存（long scoreboard stall），这正是访存瓶颈 kernel 应有的样子。按 Little 定律，填满 DRAM 需要的在途字节数约为 带宽 × 延迟 ≈ 256 GB/s × 600 ns ≈ 150 KB；而 24 个 SM × 16 个 warp × 32 lane × 每 lane 64 B（K、V 各两条 16 B 加载）≈ 790 KB，远超所需。所以 FlashInfer 的 occupancy 是本项目的 1.3～2 倍，速度却一样。
- **wave 量化存在，但默认 split 已经避开**：强制不切分时，B=16、ctx 2K 只有 128 个 CTA（1.33 波，第二波只用到三分之一的 GPU），慢 15%（635 µs）；默认的 2 段切分（2.67 波）与 FlashInfer 持平。把 split 数凑成整数波（如 3 段、4.00 波）没有带来可测的收益。
- **小 batch**：B=1、ctx 512/2K 时，本项目 17.6/45.0 µs，FlashInfer 18.2/46.7 µs（单次采样），同样持平。

## 端到端：接入 nano-vllm（Qwen3-0.6B，bf16，RTX 4060 Laptop）

### 接入方式

`flashdecode/integrations/nanovllm.py` 用 monkey-patch 替换 nano-vllm 的 decode attention，prefill 仍使用 flash-attn：

- **零拷贝读取 nano-vllm 的 KV 布局**：nano-vllm 的布局是 `[块, 块内位置, KV head, D]`（NHD）。kernel 改为按 stride 寻址，通过 permute 视图直接读取，不复制数据。
- **能被 CUDA Graph 捕获**：`max_seq_len` 固定取 `max_model_len`，捕获时选定的切分配置对之后所有 replay 都有效。
- **INT8 模式**（`kv_dtype="int8"`）：
  - 缓存按 int8 加 fp32 scale 分配，按 nano-vllm 原有的显存预算规则计算块数。
  - 写入 KV 时用一个 Triton kernel 量化，CUDA Graph 填充用的 slot -1 会被跳过。
  - 抢占后重新 prefill 会命中前缀缓存，此时只把用到的块还原成 bf16，再交给 flash-attn。

**数值验证**：在真实配置下（bf16、NHD 布局、块大小 256、Qwen3 的 GQA），两边与 fp32 标准答案的最大误差几乎相同：本 kernel 3.56e-3，flash-attn 3.58e-3。贪心生成会在若干 token 后分叉，这是 bf16 累加顺序不同导致近似并列的 argmax 翻转，属于正常现象。

### 测试方法：同进程 A/B

笔记本 GPU 的频率会在几分钟内变化一倍以上。实测同一配置分两个进程先后运行，flash-attn 的 decode 吞吐从 1198 降到 521 tok/s，代码没有任何变化。所以分进程对比不可信。

`bench_e2e_ab.py` 在同一个进程里为每个后端各捕获一套 CUDA Graph，decode 步轮流使用。为了 INT8 能参与，同时维护 bf16 和 INT8 两份缓存，每一步两份都写入。只统计"同一轮里 batch 大小相同"的相邻步，按配对比值取中位数。负载与 nano-vllm 自带的 bench 相同：256 条请求，输入和输出长度都在 100～1024 token 之间随机。

| decode 后端 | 相对 flash-attn 的单步加速（中位数） | p10 ～ p90 | 配对轮数 |
|---|---|---|---|
| flash-attn（基线） | 1.00× | — | — |
| FlashDecode-KV bf16 | **1.019×** | 0.995 ～ 1.047 | 2065 |
| FlashDecode-KV INT8 | **1.315×** | 1.165 ～ 1.361 | 2065 |

（`results/e2e_ab3.json`。两后端版本单独测得 1.021×，见 `results/e2e_ab.json`，结果一致。）

### 消融：1.32× 来自哪里（`results/ablation/summary.json`）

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

### INT8 的容量收益（分进程，`results/e2e_int8_only.json` 与 `results/e2e_flash_attn_cap.json`）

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

### 结论与局限

- bf16 decode 与 flash-attn 基本持平，略快约 2%。这个负载下 attention 已经受显存带宽限制，两个 kernel 都接近上限，bf16 很难再有大幅提升。
- 真正的收益来自 **INT8 KV Cache**：单步快 1.32×，容量 1.95×；跨进程端到端吞吐 3 轮中位数 1.27×（1.09～1.72×，受降频影响大）。
- **还没做**：
  - 前缀缓存密集的负载。INT8 下命中前缀缓存时要先还原成 bf16，有额外开销。

## 质量评估：INT8 KV 对 PPL 的影响（WikiText-2 test，`bench/eval_ppl.py`）

### 方法

- **数据与指标**：WikiText-2 test 全集共 299,078 token，切成 146 段，每段 2048 token，teacher-forcing。指标有三个：PPL、相对 bf16 的逐 token KL、top-1 一致率。KL 和 top-1 比 PPL 更敏感。
- **模拟量化**：每层 RoPE 之后的 K 和 V 先量化、再还原，然后算 attention（统一用 fp32）。所有 token 都量化，比真实部署更悲观——部署时 prefill 阶段读的是未量化的 K/V。
- **与 kernel 等价**：`test_eval_fake_quant_matches_kernel_int8` 验证了模拟量化与 kernel 读真实 INT8 缓存的输出一致，所以这里的结果代表 kernel 的实际行为。

### 发现：误差几乎全部来自 K 的离群通道

Qwen3 RoPE 之后的 K 有少数幅度极大的通道。Qwen3-0.6B 第 0 层"每 token 最大值 / 中位数"达到 219，V 只有约 5。每个 token 只用一个 scale 时，量化步长被这几个离群通道撑大，**大部分 K 元素会被量化成 0**。下表中"只量化 K"和"只量化 V"两行证实了这一点：只量化 V 几乎没有损失，误差都来自 K。

### K 通道平滑（零运行时开销）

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

![INT8 质量](docs/int8_quality.png)

\* PPL 略低于基线不代表质量更好。以更敏感的 KL（0.0033）和 top-1（97.7%）为准，这一点 PPL 差异属于噪声。

原始数据见 `results/ppl_qwen3_0.6b.json`、`results/ppl_qwen3_1.7b.json`，2 的幂一行见 `results/ppl_p2_qwen3_*.json`。

### 端到端验证：nano-vllm 内的贪心续写（`bench/e2e_quality_nanovllm.py`）

从 WikiText-2 test 均匀取 128 段、每段 512 token 作为 prompt，贪心（argmax）续写 256 token，与 bf16 flash-attn decode 的输出逐 token 比较。同一进程、同一批 prompt，三个 decode 后端轮流跑，每轮之间清空前缀缓存。

| Decode 后端（相对 bf16 flash-attn） | 0.6B 完全一致 | 0.6B 首个分歧位置（均值/中位数） | 1.7B 完全一致 | 1.7B 首个分歧位置（均值/中位数） |
|---|---|---|---|---|
| 本项目 bf16 kernel（浮点舍入噪声下限） | 30.5% | 101.9 / 37.5 | 29.7% | 107.9 / 47.0 |
| INT8 | 9.4% | 38.8 / 16.0 | 1.6% | 27.3 / 16.0 |
| **INT8 + K 平滑（并入权重）** | **17.2%** | **66.2 / 25.0** | **18.0%** | **77.2 / 33.5** |

- **bf16 输出不变**：并入权重前后，flash-attn 和本项目 bf16 kernel 在全部 128 × 256 个 token 上的输出完全相同，端到端证实了并入是精确的。
- **INT8 更接近 bf16**：K 平滑后，首个分歧位置的均值提高到 1.7～2.8 倍。
- **如何解读**：贪心续写只要有一个 token 不同就会一路分叉，所以这个指标很严格。即使两个 bf16 实现之间，也只有约 30% 的续写完全一致，这是浮点累加顺序带来的噪声下限。按首个分歧位置均值算，K 平滑把 INT8 与这个下限的差距缩小了 43%（0.6B）和 62%（1.7B）。
- **运行时开销为零**：只改了两组权重的数值，计算图和 kernel 都没变，所以吞吐不受影响，前面的端到端吞吐数据仍然适用。

原始数据见 `results/e2e_quality_qwen3_*.json`。

### 结论

- 不加平滑的 INT8 在 PPL 上只增加 0.2%～1.8%，但 KL 和 top-1 表明它确实改变了约 6%～9% 的 top-1 预测。小模型更敏感。
- **K 通道平滑把 0.6B 的 PPL 增幅从 1.79% 降到 0.33%，KL 降到约 1/9**（实际部署的 2 的幂版本；1.7B 的 KL 降到约 1/6），top-1 一致率达到 97%～98%，而且部署时不增加任何计算。已在 nano-vllm 中并入权重，bf16 输出按位不变，INT8 的贪心续写明显更接近 bf16。
- INT4 即使加了分组和平滑，PPL 仍然增加 9%～14%，在这两个模型上还不可用。需要 KIVI 那样对 K 按通道、跨 token 分组量化，或者保留离群通道。

## 更大的模型：Qwen3-4B / 8B（RTX 4090，24 GB）

要回答的问题：模型变大后，单步时间更多花在读权重上，INT8 KV Cache 还有用吗？

INT8 组都开启 K 平滑（2 的幂）。汇总见 `results/24gb/summary.md` 和 `results/24gb_8b/summary.md`，原始数据在同一目录。

### 容量与吞吐（分进程，每组重复 3 次）

负载：输入和输出长度都在 100～1024 token 之间随机，4B 共 512 条请求，8B 共 256 条，两者都超出 KV 容量。表中为中位数，倍数按每次重复分别计算后取中位数。

| 指标 | 4B BF16 | 4B INT8 | 倍数 | 8B BF16 | 8B INT8 | 倍数 |
|---|---:|---:|---:|---:|---:|---:|
| KV 容量（token） | 86,016 | 166,912 | **1.94×** | 33,280 | 64,512 | **1.94×** |
| 平均 decode batch | 72 | 121 | 1.68× | 29 | 49 | 1.76× |
| decode 吞吐（tok/s） | 3,179 | 5,103 | **1.61×** | 1,205 | 1,967 | **1.66×** |
| 端到端输出吞吐（tok/s） | 2,401 | 3,303 | **1.38×** | 1,003 | 1,466 | **1.49×** |
| 抢占次数 | 369 | 337 | 0.91× | 196 | 177 | 0.89× |

decode 吞吐倍数在各次重复之间很接近：4B 为 1.61～1.62×，8B 为 1.63～1.67×。

### 单步速度（同进程配对，3 个随机种子）

| 模型与负载 | 每步 KV token | BF16 单步 | 换算子 | 换 INT8 | 合计 |
|---|---:|---:|---:|---:|---:|
| 4B，8 条请求 | 4,774 | 11.4 ms | 0.99× | 1.02× | 1.01× |
| 4B，256 条请求 | 48,910 | 19.5 ms | 0.96× | 1.19× | **1.14×** |
| 8B，4 条请求 | 2,387 | 18.6 ms | 0.98× | 1.02× | 1.00× |
| 8B，128 条请求 | 18,640 | 22.4 ms | 0.98× | 1.07× | **1.04×** |

这组实验要同时放 BF16 和 INT8 两份缓存，能放的 token 比单独一份 BF16 还少，所以没有覆盖 INT8 容量翻倍后的大 batch。

- **为什么 8B 单步只快 1.04×，decode 吞吐却有 1.66×**：读权重的时间每步基本固定，与 batch 大小无关。INT8 让平均 batch 从 29 增加到 49，这部分时间被更多请求分摊。
- **没有收益的情况**：请求少、KV 显存够用时，合计只有 1.00～1.01×。
- **BF16 算子在 4090 上比 flash-attn 慢 1～4%**，加速全部来自 INT8。扫描 Split 目标（8/16/32/64×SM，`results/24gb_split/`，4B 高负载，1 个种子）：16×SM 时 BF16 从 0.955× 升到 0.980×，但 INT8 合计从 1.145× 降到 1.139×；64×SM 时合计降到 1.09×。没有对 INT8 更好的设置，所以保留 8×SM。

### 精度

WikiText-2 test，共 298,862 token：

| 模型 | 方案 | PPL | ΔPPL | KL | top-1 不一致率 |
|---|---|---:|---:|---:|---:|
| 4B | BF16 | 13.660 | — | — | — |
| 4B | INT8 | 13.675 | +0.11% | 0.00452 | 2.45% |
| 4B | INT8 + K 平滑 | 13.650 | −0.08% | 0.00237 | 1.95% |
| 8B | BF16 | 9.724 | — | — | — |
| 8B | INT8 | 9.701 | −0.23% | 0.00463 | 2.50% |
| 8B | INT8 + K 平滑 | 9.712 | −0.12% | 0.00194 | 1.83% |

PPL 略低不代表质量更好。大模型对 INT8 本来就不敏感，不加平滑的 KL 只有 0.6B 的约 1/9，所以 K 平滑的作用也比 0.6B 上小。

GSM8K（`bench/eval_gsm8k.py`）：零样本，关闭 thinking，贪心解码，在 nano-vllm 中真实生成。“本项目 BF16”与基线精度相同，它和基线的差异就是浮点累加顺序带来的**噪声下限**。

| 方案 | 4B，test 1319 题 | 8B，test 1319 题 | 4B，train 7473 题 |
|---|---:|---:|---:|
| flash-attn BF16（基线） | 92.34% | 93.10% | 93.86% |
| 本项目 BF16（噪声对照） | 91.89%（p=0.41） | 93.03%（p=1.00） | 93.84%（p=1.00） |
| INT8 | 92.34%（p=1.00） | 92.65%（p=0.36） | 93.92%（p=0.74） |
| INT8 + K 平滑 | 91.43%（p=0.10） | 92.65%（p=0.33） | 93.96%（p=0.55） |

（p 为相对基线的精确 McNemar 检验，按题配对。）

- **没有测出显著掉分，但不等于证明无损**。把两个模型的 test 合并，INT8 + K 平滑低 0.68 个百分点，p=0.044，处在边缘。因此又在 4B 上用 train 的 7473 题复查，差异变为 +0.11，没有重现。8B 没有做同样的复查。
- **train 只用来比较各方案的差异**：模型可能见过这些题，绝对分数偏高，不作为成绩。
- **K 平滑改善了 KL 和 top-1，但没有带来可测的 GSM8K 提升**。

### 复现

```bash
bash scripts/run_24gb.sh        # 4B 精度、消融、容量，8B 小并发
bash scripts/run_24gb_more.sh   # 8B 精度、高负载、容量，GSM8K
```

## FP8（E4M3）KV Cache

INT8 之后又加了 FP8 E4M3 格式的 KV Cache，量化粒度与 INT8 相同：每个 (token, head) 一个 fp32 scale，scale = amax / 448。

- **kernel**：缓存类型为 `__nv_fp8_e4m3`，与 INT8 共用同一套模板，只是反量化不同。反量化用 sm_89 的硬件指令，一次把两个 FP8 转成 half2（`__nv_cvt_fp8x2_to_halfraw2`，SASS 中为 `F2FP.F16.E4M3.UNPACK_B`），再乘 scale。
- **写入时量化（Triton）**：踩到一个坑。Triton 把 fp32 转成 e4m3 时会先转成 bf16，等于舍入了两次。例如 272.16 先变成 272，正好落在 256 和 288 中间，再按偶数舍入成 256，而正确结果是 288。约 0.3% 的元素因此和 PyTorch 不一致。修法是先在 fp32 里把值舍入到 e4m3 的格点上（最近偶数，正规数保留 3 位尾数，次正规数步长 2^-9），这样后面的类型转换是精确的。修完后与 PyTorch 的结果逐值一致（测试里检查），字节上只剩 ±0 的区别。
- **nano-vllm**：`kv_dtype="fp8"` 只分配 FP8 缓存；`"dual3"` 同时写 bf16、INT8、FP8 三份缓存，供同进程 A/B 和质量对比使用。

### 速度（`results/fp8_vs_flashinfer.csv`，FlashInfer 0.7.6，逐次交替测量）

| batch | ctx | 本项目 fp16 µs | 本项目 INT8 µs | 本项目 FP8 µs | FlashInfer FP8 µs | 本项目 FP8 / FlashInfer FP8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 27.6 | 24.6 | 24.6 | 21.5 | 1.14 |
| 1 | 2048 | 61.4 | 46.1 | 45.1 | 38.9 | 1.16 |
| 1 | 8192 | 202.8 | 115.7 | 114.7 | 109.6 | 1.05 |
| 1 | 16384 | 382.0 | 213.0 | 212.0 | 204.8 | 1.04 |
| 4 | 512 | 62.5 | 46.1 | 45.1 | 39.9 | 1.13 |
| 4 | 2048 | 201.7 | 115.7 | 114.7 | 109.6 | 1.05 |
| 4 | 8192 | 654.3 | 397.3 | 394.2 | 388.1 | 1.02 |
| 4 | 16384 | 1359.9 | 767.0 | 766.5 | 746.5 | 1.03 |
| 16 | 512 | 202.8 | 119.8 | 118.8 | 105.5 | 1.13 |
| 16 | 2048 | 654.3 | 414.7 | 406.5 | 382.0 | 1.06 |
| 16 | 8192 | 2663.4 | 1473.0 | 1455.1 | 1379.8 | 1.05 |
| 16 | 16384 | 5755.9 | 3043.3 | 3029.0 | 2704.4 | 1.12 |
| 32 | 512 | 379.4 | 220.7 | 216.1 | 204.8 | 1.06 |
| 32 | 2048 | 1200.1 | 729.6 | 729.6 | 755.2 | 0.97 |
| 32 | 8192 | 5207.6 | 2842.6 | 2806.8 | 2805.2 | 1.00 |

（B=32、ctx 16K 同样因显存超限、发生换页而不列入。）

- **FP8 与 INT8 速度相同**，大多数配置比 fp16 快 1.6～1.9×（B≤4 的短上下文为 1.1～1.4×）。两者读的字节数一样，硬件转换指令让 FP8 的反量化不比 INT8 慢。
- **比 FlashInfer 的 FP8 慢 0～16%**，短上下文差得多一些。这个对比并不完全对等：FlashInfer 的 FP8 decode 用的是全局 scale（这里取 1，和 vLLM 默认一样），不用读 scale；本项目每个 (token, head) 都要读一个 fp32 scale，并且 kernel 里多一次乘法。短上下文时这些固定开销占比更高。下面的质量结果说明，这个代价换来了明显更好的精度。

### 质量（WikiText-2 test 前 40 个 chunk，约 8.2 万 token，`results/ppl_fp8_qwen3_*.json`）

同一次运行里对比所有方案，基线是 bf16 KV。KL 和 top-1 一致率都是相对 bf16 的。

| 方案 | 0.6B ΔPPL | 0.6B KL | 0.6B top-1 | 1.7B ΔPPL | 1.7B KL | 1.7B top-1 |
|---|---:|---:|---:|---:|---:|---:|
| INT8，每 (token, head) 一个 scale | +1.87% | 0.0409 | 90.95% | +0.34% | 0.0237 | 94.30% |
| INT8 + K 平滑（2 的幂，并入权重） | +0.30% | **0.0047** | **96.58%** | −0.09% | **0.0040** | **97.54%** |
| FP8，scale 固定为 1（vLLM 默认） | +1.19% | 0.0151 | 93.60% | −2.20% | 0.0119 | 95.67% |
| FP8，每 (token, head) 一个 scale | +0.01% | 0.0077 | 95.61% | −0.03% | 0.0067 | 96.65% |
| FP8，只量化 K（V 保持 bf16） | −0.00% | 0.0069 | 95.80% | −0.04% | 0.0062 | 96.88% |
| FP8 + K 平滑 | −0.10% | 0.0077 | 95.51% | −0.25% | 0.0067 | 96.69% |

结论：

- **FP8 不需要校准就能处理 K 的离群通道**：同样是每 (token, head) 一个 scale，FP8 的 KL 只有 INT8 的 1/5～1/3.5。原因是 INT8 的格点是均匀的，离群通道把 scale 撑大后，普通通道只剩很少几个量化级；FP8 是浮点，每个元素都有约 3 位有效尾数的相对精度，小值不会被压没。
- **所以 K 平滑对 FP8 几乎没用**（KL 0.0077 → 0.0077），而对 INT8 是决定性的（0.041 → 0.0047）。
- **最好的组合仍是 INT8 + K 平滑**：KL 比 FP8 再低约 40%。两者字节数相同、速度相同，区别是 INT8 需要一次离线校准（16 个 chunk 的训练集文本）并改写两组 norm 权重；FP8 开箱即用。
- **per-token scale 有必要**：scale 固定为 1 时 KL 是 per-token scale 的 1.8～2 倍。1.7B 上它的 PPL 反而低了 2.2%，但 KL 和 top-1 显示它离 bf16 更远，这又是一个 PPL 会误导的例子。
- **局限**：只评估了前 40 个 chunk（全集 146 个），因为每个 chunk 要跑 7 种方案；子集与全集的结果接近：例如 0.6B 上 INT8 + K 平滑的 KL 在子集上为 0.00467，全集为 0.00465（`results/ppl_p2_qwen3_0.6B.json`）。

## 路线图

- [x] **M2-v1** Split-KV 分页 decode kernel（fp16/bf16，GQA 1/2/4/8，D 64/128）
- [x] **M3-v1** INT8 KV Cache 读取路径 + PyTorch 量化
- [x] **M1** 跑通 nano-vllm + Qwen3-0.6B 基线（WSL2）
- [x] **M2-v2** 子组多 token 并行 + 16 B 向量化加载 + Split 目标扫参（fp16 与 SDPA dense 持平或更快，INT8 达到 1.6～2.9×）
- [x] **M2-v3a** 与 FlashInfer 0.7.6 对比（逐次交替 + 噪声对照）：fp16 持平，INT8 快 1.2～2.0×；最小分段 256→128 修正 B=1 短上下文
- [x] **M2-v3b** Nsight Compute 锁频分析：DRAM 利用率 96～97%，与 FlashInfer 持平；33% occupancy 已足够（Little 定律）；"180 GB/s"来自长时间测量时的频率行为，不是 kernel 问题
- [x] **M3-v2a** 写入时量化（Triton），INT8 缓存分配，INT8 下的前缀缓存 prefill
- [x] **M3-v2b** WikiText-2 PPL/KL 评估：定位 K 离群通道；K 通道平滑把 INT8 的 KL 降到约 1/11～1/7
- [x] **M3-v3** 在 nano-vllm 中把 K 平滑（2 的幂）并入 q_norm/k_norm 权重：bf16 输出按位不变，INT8 首个分歧位置均值提高 1.7～2.8 倍
- [x] **M3-v4** FP8（E4M3）KV Cache：硬件 fp8x2 转换，速度与 INT8 相同，比 FlashInfer FP8（全局 scale）慢 0～16%；KL 为 INT8 的 1/5～1/3.5，无需校准；修复 Triton fp32→e4m3 的两次舍入
- [x] **M4** 接入 nano-vllm（CUDA Graph），同进程 A/B：bf16 1.02×，INT8 1.31×；INT8 容量 1.95×，跨进程 decode 吞吐 3 轮中位数 1.43×（1.19～1.88×）
- [x] **M4-v2** Qwen3-4B/8B（RTX 4090）：容量 1.94×，decode 吞吐 1.61×/1.66×；GSM8K 未测出显著差异
- [ ] **M5** Nsight Compute Roofline 分析 + 技术博客
