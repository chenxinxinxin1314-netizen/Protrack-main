#!/usr/bin/env bash
set -euo pipefail

GPU_ID=1
MEM_LIMIT_MB=2000
UTIL_LIMIT=20
PROJECT=/data1/cx/Protrack-main
RUN_DIR=$PROJECT/exps/dancetrack_baseline/run3
CKPT=$RUN_DIR/checkpoint_last.pth

cd $PROJECT
echo "[$(date "+%F %T")] waiting for GPU${GPU_ID} to be idle before resuming DanceTrack run3" | tee -a $RUN_DIR/resume_monitor.log
while true; do
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU_ID | tr -d "[:space:]")
  UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i $GPU_ID | tr -d "[:space:]")
  if [[ ${MEM:-999999} -lt $MEM_LIMIT_MB && ${UTIL:-100} -lt $UTIL_LIMIT ]]; then
    echo "[$(date "+%F %T")] GPU${GPU_ID} idle: mem=${MEM}MiB util=${UTIL}%, starting resume" | tee -a $RUN_DIR/resume_monitor.log
    break
  fi
  echo "[$(date "+%F %T")] GPU${GPU_ID} busy: mem=${MEM}MiB util=${UTIL}%, checking again in 300s" | tee -a $RUN_DIR/resume_monitor.log
  sleep 300
done

export CUDA_VISIBLE_DEVICES=$GPU_ID
export PATH=/home/cxin/.conda/envs/PuTR/bin:$PATH
python main.py $(cat configs/dancetrack_baseline.args) --output_dir $RUN_DIR --resume $CKPT 2>&1 | tee -a $RUN_DIR/output.log
