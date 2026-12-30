#!/usr/bin/env bash
# Larger models on a 24 GB card (RTX 4090): does the INT8 KV gain hold when weights dominate the step?
#   bash scripts/run_24gb.sh          # full run: Qwen3-4B, plus one Qwen3-8B point
#   bash scripts/run_24gb.sh --smoke  # Qwen3-0.6B with tiny workloads, to test this script on any 8 GB card
#   bash scripts/run_24gb.sh --skip-setup [--smoke]
# Finished steps are skipped on a re-run (delete the output file to redo one), so an interrupted run can continue.
# Overrides: MODEL_ROOT, DATA_DIR, GPU_MEM, SKIP_8B=1, HF_ENDPOINT, and those of setup_env.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

SMOKE= SETUP=1
for a in "$@"; do
  case $a in
    --smoke) SMOKE=1 ;;
    --skip-setup) SETUP= ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

MODEL_ROOT=${MODEL_ROOT:-$HOME/huggingface}
DATA_DIR=${DATA_DIR:-$HOME/datasets/wikitext2}
SCHEMES="none int8_tok_head int8_ksmooth_p2"
# A load is "name num_seqs max_len": prompt and output lengths are uniform in [100, max_len].
if [ "$SMOKE" ]; then
  MAIN=Qwen3-0.6B OUT=results/24gb_smoke GPU_MEM=${GPU_MEM:-0.90} SEEDS="0" REPS="1"
  LOADS=("low 4 160" "high 24 160") CAP="48 160" PPL_ARGS="--max-chunks 2 --calib-chunks 2" SKIP_8B=1 NEED=4000
else
  MAIN=Qwen3-4B OUT=results/24gb GPU_MEM=${GPU_MEM:-0.90} SEEDS="0 1 2" REPS="1 2 3"
  LOADS=("low 8 1024" "high 256 1024") CAP="512 1024" PPL_ARGS="" NEED=20000
fi
mkdir -p "$OUT/logs"

if [ "$SETUP" ]; then
  source scripts/setup_env.sh
else
  [ "${USE_CURRENT_PYTHON:-}" ] || source .venv/bin/activate
  step() { printf '\n== %s\n' "$*"; }
fi

# run <output file> <command...>: skip if done; log to $OUT/logs; the output only appears if the command succeeded
run() {
  local out=$1; shift
  if [ -s "$out" ]; then echo "skip (done): $out"; return; fi
  local log="$OUT/logs/$(basename "${out%.*}").log"
  echo "-> $out  ($(date +%H:%M:%S), log: $log)"
  if ! "$@" --out "$out.part" >"$log" 2>&1; then
    tail -25 "$log" >&2; echo "FAILED: $out" >&2; exit 1
  fi
  mv "$out.part" "$out"
}

complete() { # every file listed in the shard index, plus the tokenizer, is there
  python - "$1" <<'PY'
import json, os, sys
d = sys.argv[1]
idx = os.path.join(d, "model.safetensors.index.json")
need = set(json.load(open(idx))["weight_map"].values()) if os.path.exists(idx) else {"model.safetensors"}
sys.exit(not all(os.path.exists(os.path.join(d, f)) for f in need | {"config.json", "tokenizer.json", "tokenizer_config.json"}))
PY
}
fetch_model() { complete "$MODEL_ROOT/$1" || hf download "Qwen/$1" --local-dir "$MODEL_ROOT/$1"; }

step "Model and data"
fetch_model "$MAIN"
for split in train test; do
  [ -f "$DATA_DIR/$split.parquet" ] || {
    hf download Salesforce/wikitext "wikitext-2-raw-v1/$split-00000-of-00001.parquet" --repo-type dataset --local-dir "$DATA_DIR"
    mv "$DATA_DIR/wikitext-2-raw-v1/$split-00000-of-00001.parquet" "$DATA_DIR/$split.parquet"
  }
done

step "Machine"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,clocks.max.memory,power.limit --format=csv | tee "$OUT/gpu.csv"
python - <<'PY' | tee "$OUT/versions.txt"
import torch, triton, transformers, flash_attn
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| triton", triton.__version__,
      "| transformers", transformers.__version__, "| flash-attn", flash_attn.__version__)
PY
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)" | tee -a "$OUT/versions.txt"
python bench/mem_plan.py "$MODEL_ROOT/$MAIN" --gpu-mem "$GPU_MEM" --need-dual "$NEED"

if [ "$SETUP" ]; then
  step "Kernel tests on this GPU"
  python -m pytest tests -q
fi

step "1/3 Accuracy: WikiText-2 PPL and top-1, before and after K smoothing ($MAIN)"
CALIB="$OUT/calib_$MAIN.pt"
run "$OUT/ppl_$MAIN.json" python bench/eval_ppl.py --model "$MODEL_ROOT/$MAIN" --data "$DATA_DIR/test.parquet" \
  --calib-data "$DATA_DIR/train.parquet" --schemes $SCHEMES --save-calib "$CALIB" $PPL_ARGS

# Speed is measured with the same K smoothing whose accuracy was just measured.
ablate() { # model load num_seqs max_len extra...
  local model=$1 load=$2 n=$3 len=$4; shift 4
  local raws=()
  for s in $SEEDS; do
    local raw="$OUT/raw_${model}_${load}_seed$s.json"
    run "$OUT/ab_${model}_${load}_seed$s.json" python bench/bench_e2e_ab.py --model "$MODEL_ROOT/$model" --seed "$s" \
      --shuffle-arms --num-seqs "$n" --max-input "$len" --max-output "$len" --gpu-mem "$GPU_MEM" --dump "$raw" "$@"
    raws+=("$raw")
  done
  python bench/ablation.py "${raws[@]}" --out "$OUT/ablation_${model}_${load}.json" >/dev/null
}

step "2/3 Step-time ablation: flash-attn BF16 / our kernel BF16 / our kernel INT8"
for l in "${LOADS[@]}"; do
  read -r name n len <<<"$l"
  ablate "$MAIN" "$name" "$n" "$len" --k-smooth "$CALIB"
done

step "3/3 Capacity and throughput: one cache per process, order alternates between repeats"
read -r n len <<<"$CAP"
for r in $REPS; do
  arms="flash_attn int8"
  [ $((r % 2)) = 0 ] && arms="int8 flash_attn"
  for a in $arms; do
    extra=(--backend flash_attn)
    [ "$a" = int8 ] && extra=(--backend flashdecode --kv-dtype int8 --k-smooth "$CALIB")
    run "$OUT/cap_${MAIN}_${a}_r$r.json" python bench/bench_e2e_nanovllm.py --model "$MODEL_ROOT/$MAIN" "${extra[@]}" \
      --num-seqs "$n" --max-input "$len" --max-output "$len" --gpu-mem "$GPU_MEM" --seed "$r"
  done
done

if [ -z "${SKIP_8B:-}" ]; then
  step "Extra point: Qwen3-8B, small batch, weights dominate"
  fetch_model Qwen3-8B
  if python bench/mem_plan.py "$MODEL_ROOT/Qwen3-8B" --gpu-mem 0.94 --need-dual 5000; then
    GPU_MEM=0.94 ablate Qwen3-8B low 4 1024
  else
    echo "8B skipped"
  fi
fi

step "Summary"
python bench/summarize_24gb.py "$OUT" | tee "$OUT/summary.md"
tar czf "$OUT.tar.gz" "$OUT"
echo "Done. Copy this one file off the machine before releasing it: $OUT.tar.gz"
