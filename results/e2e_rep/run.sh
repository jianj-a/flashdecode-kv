#!/bin/bash
cd ~/projects/flashdecode-kv; source .venv/bin/activate
for r in 1 2 3; do for arm in fa i8; do
  echo "== round $r $arm start $(date +%T)"
  if [ $arm = fa ]; then a="--backend flash_attn"; else a="--backend flashdecode --kv-dtype int8"; fi
  timeout 900 python bench/bench_e2e_nanovllm.py $a --out results/e2e_rep/${arm}_r$r.json
  echo "== round $r $arm exit $? $(date +%T)"
  sleep 60
done; done
echo ALLDONE
