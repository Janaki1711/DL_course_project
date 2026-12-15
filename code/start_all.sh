#!/bin/bash
# Start or resume every training run in its own tmux session:  bash start_all.sh
# Safe to run any time: runs that are already running or finished are skipped,
# others continue from their last saved epoch (or start fresh if never started).
# Check `nvidia-smi` first; change the GPU numbers below if a card is busy.
cd ~/uw_restoration/code
PY=~/uw_restoration/condaenv/bin/python
L=~/uw_restoration/logs
mkdir -p "$L"
E=60      # epochs for AE / AE-noskip / CVAE / GAN  (about 41k updates)
ED=80     # epochs for diffusion                 (about 54k updates)

run() {  # run <name> <gpu> <wait-for-session or -> <train.py args...>
  local name=$1 gpu=$2 wait=$3; shift 3
  if tmux has-session -t "$name" 2>/dev/null; then echo "$name: already running"; return; fi
  if grep -q "^finished" "$L/$name.log" 2>/dev/null; then echo "$name: finished, skipping"; return; fi
  local cmd="CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY train.py --name $name $* --resume 2>&1 | tee -a $L/$name.log"
  if [ "$wait" != "-" ]; then
    cmd="while tmux has-session -t $wait 2>/dev/null; do sleep 60; done; $cmd"
    echo "$name: queued on GPU $gpu after $wait"
  else
    echo "$name: started on GPU $gpu"
  fi
  tmux new -d -s "$name" "$cmd"
}

#   name       GPU  wait-for  args
run ae         0    -         --model ae        --epochs $E
run ae_noskip  0    -         --model ae_noskip --epochs $E
run gan        1    -         --model gan       --epochs $E
run cvae       1    gan       --model cvae      --epochs $E
run diffusion  2    -         --model diffusion --epochs $ED --lr 1e-4 --val_every 10 --val_n 64
