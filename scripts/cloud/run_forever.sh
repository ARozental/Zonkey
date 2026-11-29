#!/bin/bash
# Keep a training run alive on a machine that can be taken away or restarted (a spot instance):
# start it, and whenever it ends with an error start it again from the newest checkpoint.
#
#   scripts/cloud/run_forever.sh <config json> [number of GPUs]
#
# Environment: PYTHON (default: python), ZONKEY_CKPT_DIR (default: <repo>/checkpoints),
# DRY=1 prints the command it would run and exits.
# Stops when the run ends without an error (MAX_STEPS reached), when the file <repo>/STOP exists,
# or after 5 failures that each came within 10 minutes of their start (a crash loop).
# A checkpoint file is complete as soon as it exists: the trainer writes a sibling temporary file
# and renames it (utils/helper_functions.py, SameDirCheckpointIO).
CFG=$1; GPUS=$2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PYTHON:-python}
CKPTS=${ZONKEY_CKPT_DIR:-$REPO/checkpoints}
LOGS=$REPO/run_logs; mkdir -p "$LOGS"
[ -f "$CFG" ] || { echo "config not found: $CFG"; exit 1; }
export ZONKEY_NO_TB_SERVER=${ZONKEY_NO_TB_SERVER:-1} HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
quick=0
while true; do
  [ -e "$REPO/STOP" ] && { echo "$(date '+%F %T') STOP file: not starting"; exit 0; }
  # the rank processes of an earlier start must not inherit these
  unset LOCAL_RANK NODE_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT ZONKEY_RUN_ID ZONKEY_DATA_SEED
  newest=$(ls -t "$CKPTS"/*/*.ckpt 2>/dev/null | head -1)
  args=(scripts/train.py --param_file "$CFG")
  [ -n "$GPUS" ] && args+=(--num_gpus "$GPUS")
  [ -n "$newest" ] && args+=(--resume "$newest")
  log=$LOGS/run_$(date +%Y%m%d-%H%M%S).log
  echo "$(date '+%F %T') starting: $PY ${args[*]}  (log $log)"
  [ "${DRY:-0}" = 1 ] && exit 0
  ln -sfn "$log" "$LOGS/latest.log"
  start=$(date +%s)
  (cd "$REPO" && "$PY" "${args[@]}") > "$log" 2>&1
  code=$?
  ran=$(( $(date +%s) - start ))
  echo "$(date '+%F %T') the run ended with code $code after $ran s: $(tail -n 2 "$log" | tr '\n' ' ' | cut -c1-300)"
  [ $code -eq 0 ] && exit 0
  if [ $ran -lt 600 ]; then quick=$((quick + 1)); else quick=0; fi
  [ $quick -ge 5 ] && { echo "$(date '+%F %T') 5 quick failures in a row: giving up"; exit 1; }
  sleep 30
done
