#!/usr/bin/env bash
# After run_24gb.sh: Qwen3-8B accuracy / high load / capacity, then GSM8K on 4B and 8B.
# Results: results/24gb_8b/, results/gsm8k/. Finished outputs are skipped on a rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
MODEL_ROOT="${MODEL_ROOT:-$HOME/huggingface}"
WIKI="${DATA_DIR:-$HOME/datasets/wikitext2}"
GSM="${GSM8K:-$HOME/datasets/gsm8k/test.parquet}"   # openai/gsm8k, main/test-00000-of-00001.parquet
O=results/24gb_8b; G=results/gsm8k; M=$MODEL_ROOT/Qwen3-8B; C=$O/calib_Qwen3-8B.pt
mkdir -p $O $G
run() { local out=$1; shift; [ -s "$out" ] && return; echo "-> $out"; "$@" --out "$out.part" && mv "$out.part" "$out"; }

run $O/ppl_Qwen3-8B.json python bench/eval_ppl.py --model "$M" --data "$WIKI/test.parquet" \
  --calib-data "$WIKI/train.parquet" --schemes none int8_tok_head int8_ksmooth_p2 --save-calib $C
for s in 0 1 2; do
  run $O/ab_high_seed$s.json python bench/bench_e2e_ab.py --model "$M" --seed $s --shuffle-arms --num-seqs 128 \
    --max-input 1024 --max-output 1024 --gpu-mem 0.94 --k-smooth $C --dump $O/raw_high_seed$s.json
done
python bench/ablation.py $O/raw_high_seed*.json --out $O/ablation_Qwen3-8B_high.json
for r in 1 2 3; do
  arms="flash_attn int8"; [ $((r % 2)) = 0 ] && arms="int8 flash_attn"
  for k in $arms; do
    x="--backend flash_attn"; [ $k = int8 ] && x="--backend flashdecode --kv-dtype int8 --k-smooth $C"
    run $O/cap_Qwen3-8B_${k}_r$r.json python bench/bench_e2e_nanovllm.py --model "$M" $x --num-seqs 256 \
      --max-input 1024 --max-output 1024 --gpu-mem 0.94 --seed $r
  done
done
cp results/24gb/gpu.csv results/24gb/versions.txt $O/
python bench/summarize_24gb.py $O | tee $O/summary.md

for m in Qwen3-4B:0.90:24gb Qwen3-8B:0.94:24gb_8b; do
  IFS=: read -r N MEM D <<<"$m"
  for a in flash_attn bf16_ours int8 int8_ksmooth; do
    x=""; [ $a = int8_ksmooth ] && x="--k-smooth results/$D/calib_$N.pt"
    run $G/${N}_$a.json python bench/eval_gsm8k.py --model "$MODEL_ROOT/$N" --data "$GSM" --arm $a $x --gpu-mem $MEM
  done
  python bench/eval_gsm8k.py --compare $G/${N}_{flash_attn,bf16_ours,int8,int8_ksmooth}.json | tee $G/summary_$N.md
done
