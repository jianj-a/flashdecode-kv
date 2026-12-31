[← 返回首页](../README.md)

# 环境、文件与复现

## 测试环境

| 项目 | 版本 |
|---|---|
| GPU | RTX 4060 Laptop，8 GB，显存带宽峰值 256 GB/s |
| 系统 | Windows 11 + WSL2 Ubuntu，驱动 566.26 |
| CUDA / Python | 12.6 / 3.12 |
| PyTorch / Triton | 2.9.1+cu126 / 3.5.1 |
| flash-attn / FlashInfer | 2.8.3 / 0.7.6 |
| 推理引擎 / 模型 | nano-vllm 0.2.0（`bb823b3`）/ Qwen3-0.6B、1.7B |

以上是默认环境。Qwen3-4B/8B 的结果在租用的 RTX 4090（24 GB，驱动 580.196.07，Linux）上测得，PyTorch、Triton、flash-attn 版本相同。除 [rtx4090.md](rtx4090.md) 外，各文档的数据都来自 RTX 4060 Laptop。

## 文件说明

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

## Windows 原生构建

需要 CUDA Toolkit 12.x 和 VS 2022 Build Tools，并在 "x64 Native Tools Command Prompt" 中执行。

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

## 复现脚本

```bash
bash scripts/reproduce.sh               # 8 GB 显存：环境、编译、测试、0.6B 消融
bash scripts/reproduce.sh --with-ppl    # 加跑 WikiText-2 PPL
bash scripts/run_24gb.sh                # 24 GB 显存：4B 精度、消融、容量，8B 小并发
bash scripts/run_24gb_more.sh           # 24 GB 显存：8B 精度、高负载、容量，GSM8K
```

`reproduce.sh` 会安装固定版本的 nano-vllm（`bb823b3`），新结果写到 `results/repro/`，不覆盖仓库里的数据。下载慢时先执行 `export HF_ENDPOINT=https://hf-mirror.com PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple`。
