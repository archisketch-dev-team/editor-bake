#!/usr/bin/env bash
# Samples CPU and GPU load every 0.5 s until killed:
# epoch, cpu_busy_jiffies, cpu_total_jiffies, then per GPU "index:mem_used_MiB:util_pct" (';' separated)
out="$1"
smi=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)   # WSL keeps it off PATH
echo "epoch,cpu_busy,cpu_total,gpus" > "$out"
while :; do
  read -r _ u n s i w q sq st _ < /proc/stat
  g=$("$smi" --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
      | tr -d ' ' | tr ',' ':' | paste -sd';')
  echo "$(date +%s.%N),$((u + n + s + q + sq + st)),$((u + n + s + i + w + q + sq + st)),$g" >> "$out"
  sleep 0.5
done
