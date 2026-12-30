# Sourced by reproduce.sh and run_24gb.sh from the repo root: Python packages, pinned nano-vllm, CUDA extension.
# Overrides: NANOVLLM_DIR, CUDA_HOME, TORCH_SOURCE (pip index flags for torch), USE_CURRENT_PYTHON=1 (no .venv).
NANOVLLM_COMMIT=bb823b3
NANOVLLM_DIR=${NANOVLLM_DIR:-$PWD/third_party/nano-vllm}
TORCH_SOURCE=${TORCH_SOURCE:---index-url https://download.pytorch.org/whl/cu126}
if [ -z "${CUDA_HOME:-}" ]; then
  if [ -d /usr/local/cuda-12.6 ]; then CUDA_HOME=/usr/local/cuda-12.6; else CUDA_HOME=/usr/local/cuda; fi
fi
export CUDA_HOME PATH=$CUDA_HOME/bin:$PATH

step() { printf '\n== %s\n' "$*"; }

command -v nvcc >/dev/null || { echo "nvcc not found under CUDA_HOME=$CUDA_HOME" >&2; exit 1; }
step "Python environment"
if [ -z "${USE_CURRENT_PYTHON:-}" ]; then
  [ -d .venv ] || python3 -m venv .venv
  source .venv/bin/activate
fi
pip install -q --upgrade 'pip>=25.3'  # older pip builds -e in isolation with new setuptools: no torch there
python -c 'import torch' 2>/dev/null || pip install torch==2.9.1 $TORCH_SOURCE
python -c 'import pytest, numpy, ninja, setuptools, wheel, matplotlib, pandas, pyarrow' 2>/dev/null ||
  pip install pytest numpy ninja setuptools wheel matplotlib pandas pyarrow psutil packaging
python -c 'import flash_attn' 2>/dev/null || pip install flash-attn==2.8.3 --no-build-isolation

step "nano-vllm @ $NANOVLLM_COMMIT"
if ! python -c 'import nanovllm' 2>/dev/null; then
  [ -d "$NANOVLLM_DIR" ] || git clone https://github.com/GeeeekExplorer/nano-vllm "$NANOVLLM_DIR"
  git -C "$NANOVLLM_DIR" checkout -q "$NANOVLLM_COMMIT"
  pip install -e "$NANOVLLM_DIR"
fi

step "Build the CUDA extension"
pip install -e . --no-build-isolation  # always: a stale .so would silently test old kernels
