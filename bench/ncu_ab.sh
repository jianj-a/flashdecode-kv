#!/usr/bin/env bash
# Locked-clock A/B with Nsight Compute: total GPU time of all decode kernels
# (split + combine, or FlashInfer's) of the LAST iteration of bench/prof_decode.py.
# Usage: bench/ncu_ab.sh "<label>" <prof_decode.py args...>
label=$1; shift
out=$(mktemp)
ncu -k regex:"paged_decode|combine|BatchDecode|Merge|merge" --print-units base \
    --metrics gpu__time_duration.sum,dram__bytes_read.sum,launch__registers_per_thread,launch__grid_size,launch__waves_per_multiprocessor \
    --csv python bench/prof_decode.py --iters 12 "$@" 2>/dev/null > "$out"
python - "$label" "$out" <<'P'
import csv, sys, collections
label, path = sys.argv[1], sys.argv[2]
rows = [r for r in csv.DictReader(l for l in open(path) if l.startswith('"'))]
k = collections.OrderedDict()
for r in rows:
    k.setdefault(int(r["ID"]), {"name": r["Kernel Name"]})[r["Metric Name"]] = r["Metric Value"].replace(",", "")
import statistics
ks = list(k.values())
per_iter = len(ks) // 12
its = [ks[i * per_iter:(i + 1) * per_iter] for i in range(2, 12)]  # drop 2 warm-up iterations
ts = sorted(sum(float(x["gpu__time_duration.sum"]) for x in it) * 1e-3 for it in its)
t = statistics.median(ts)
by = sum(float(x["dram__bytes_read.sum"]) for x in its[0])
main = its[0][0]
print(f"{label:<28} median {t:8.1f} us (min {ts[0]:8.1f}, max {ts[-1]:8.1f})  {by / t / 1e3:6.1f} GB/s  grid={main['launch__grid_size']:>4} "
      f"waves={float(main['launch__waves_per_multiprocessor']):5.2f} reg={main['launch__registers_per_thread']}")
P
rm -f "$out"
