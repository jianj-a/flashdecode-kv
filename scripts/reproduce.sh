#!/usr/bin/env bash
# One-command reproduction: environment -> build -> tests -> ablation -> (optional) PPL -> figures.
#   bash scripts/reproduce.sh            # build, tests, 3-arm ablation on seed 0, figures (new results in results/repro)
#   bash scripts/reproduce.sh --with-ppl # also run the WikiText-2 PPL evaluation
# Needs: Linux/WSL2, NVIDIA GPU (8 GB), Python 3.10-3.12, a CUDA toolkit matching the torch wheel (12.6).
# Overrides: MODEL_DIR, NANOVLLM_DIR, DATA_DIR, CUDA_HOME, HF_ENDPOINT (e.g. https://hf-mirror.com)
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_DIR=${MODEL_DIR:-$HOME/huggingface/Qwen3-0.6B}
DATA_DIR=${DATA_DIR:-$HOME/datasets/wikitext2}
OUT=results/repro
mkdir -p "$OUT"

source scripts/setup_env.sh

step "Model"
[ -f "$MODEL_DIR/config.json" ] || hf download Qwen/Qwen3-0.6B --local-dir "$MODEL_DIR"

step "Tests"
python -m pytest tests -q

step "Ablation: flash-attn BF16 / our kernel BF16 / our kernel INT8"
python bench/bench_e2e_ab.py --model "$MODEL_DIR" --seed 0 --shuffle-arms \
  --out "$OUT/ab_seed0.json" --dump "$OUT/raw_seed0.json"
python bench/ablation.py "$OUT/raw_seed0.json" --out "$OUT/summary.json"

if [ "${1:-}" = "--with-ppl" ]; then
  step "WikiText-2 PPL, before and after K smoothing"
  for split in train test; do
    [ -f "$DATA_DIR/$split.parquet" ] || {
      hf download Salesforce/wikitext "wikitext-2-raw-v1/$split-00000-of-00001.parquet" --repo-type dataset --local-dir "$DATA_DIR"
      mv "$DATA_DIR/wikitext-2-raw-v1/$split-00000-of-00001.parquet" "$DATA_DIR/$split.parquet"
    }
  done
  python bench/eval_ppl.py --model "$MODEL_DIR" --data "$DATA_DIR/test.parquet" --calib-data "$DATA_DIR/train.parquet" \
    --schemes none int8_tok_head int8_ksmooth_p2 --out "$OUT/ppl_0.6B.json"
fi

step "Figures (from the committed results)"
python bench/plot_results.py
echo "Done. New numbers: $OUT"
