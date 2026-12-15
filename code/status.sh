#!/bin/bash
# Quick training progress report:  bash status.sh
L=~/uw_restoration/logs

echo "== tmux sessions"
tmux ls 2>/dev/null || echo "(none running)"
echo
echo "== GPUs (index, memory used, utilisation)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo
printf "%-10s %-9s %-8s %-10s %-10s %s\n" RUN EPOCH TIME LAST_PSNR BEST_PSNR STATE
for f in "$L"/*.log; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .log)
  last=$(grep "^epoch" "$f" | tail -1)
  ep=$(echo "$last" | awk '{print $2}')
  t=$(echo "$last" | grep -o '([0-9]*s)')
  lp=$(grep "^  val PSNR" "$f" | tail -1 | sed 's/.*PSNR=\([0-9.]*\).*/\1/')
  bp=$(grep "^  val PSNR" "$f" | sed 's/.*PSNR=\([0-9.]*\).*/\1/' | sort -n | tail -1)
  if grep -q "^finished" "$f"; then st="DONE"
  elif tmux has-session -t "$n" 2>/dev/null; then st="running"
  elif grep -q "Error" "$f"; then st="CRASHED (see log)"
  else st="stopped"; fi
  printf "%-10s %-9s %-8s %-10s %-10s %s\n" "$n" "${ep:--}" "${t:--}" "${lp:--}" "${bp:--}" "$st"
done
