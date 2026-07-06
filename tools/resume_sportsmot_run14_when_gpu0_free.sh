#!/usr/bin/env bash
set -euo pipefail

ROOT=/data1/cx/Protrack-main
RUN_DIR="$ROOT/exps/sportsmot/run14"
CKPT="$RUN_DIR/checkpoint_last.pth"
ARGS="$RUN_DIR/sportsmot.args"
LOG="$RUN_DIR/output.log"
MONITOR="$RUN_DIR/resume_monitor.log"

MEM_LIMIT_MIB=${MEM_LIMIT_MIB:-2000}
UTIL_LIMIT=${UTIL_LIMIT:-20}
SLEEP_SECONDS=${SLEEP_SECONDS:-120}

timestamp() {
    date '+%Y-%m-%d %H:%M:%S'
}

echo "[$(timestamp)] waiting for GPU0 to be idle before resuming SportsMOT run14" | tee -a "$MONITOR"

while true; do
    read -r mem util < <(
        nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i 0 \
            | awk -F, '{gsub(/ /, "", $1); gsub(/ /, "", $2); print $1, $2}'
    )

    if (( mem < MEM_LIMIT_MIB && util < UTIL_LIMIT )); then
        echo "[$(timestamp)] GPU0 idle: mem=${mem}MiB util=${util}%, resuming" | tee -a "$MONITOR"
        break
    fi

    echo "[$(timestamp)] GPU0 busy: mem=${mem}MiB util=${util}%, checking again in ${SLEEP_SECONDS}s" | tee -a "$MONITOR"
    sleep "$SLEEP_SECONDS"
done

cd "$RUN_DIR"
export CUDA_VISIBLE_DEVICES=0
export PATH=/home/cxin/.conda/envs/PuTR/bin:$PATH

{
    echo
    echo "[$(timestamp)] Resuming SportsMOT run14 from $CKPT"
    python "$ROOT/main.py" $(tr '\n' ' ' < "$ARGS") --output_dir . --resume "$CKPT"
} 2>&1 | tee -a "$LOG"
