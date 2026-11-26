#!/usr/bin/env bash
# Run a long job in a detached byobu session (survives a closed terminal), inside the conda env,
# at lower CPU/IO priority, with output in logs/<name>.log.
# Usage: bash scripts/launch.sh <name> <gpu-id> <command ...>
#   e.g. bash scripts/launch.sh feat-vit 0 python scripts/extract_features.py --backbone ViT-B/16
# Attach with: byobu attach -t cvp-<name>
set -eo pipefail
NAME="$1"; GPU="$2"; shift 2
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_NAME="${TDAP_ENV:-tdap}"
mkdir -p "$REPO/logs"
LOG="$REPO/logs/$NAME.log"
CMD=$(printf '%q ' "$@")
INNER="cd $(printf '%q' "$REPO") \
 && source \$(conda info --base 2>/dev/null || echo \$HOME/anaconda3)/etc/profile.d/conda.sh \
 && conda activate $ENV_NAME \
 && export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1 \
 && echo \"[\$(date)] $CMD\" | tee -a $(printf '%q' "$LOG") \
 && nice -n 10 $CMD 2>&1 | tee -a $(printf '%q' "$LOG"); echo \"[\$(date)] exit \${PIPESTATUS[0]}\" | tee -a $(printf '%q' "$LOG"); exec bash"
byobu new-session -d -s "cvp-$NAME" -c "$REPO" "bash -lc $(printf '%q' "$INNER")"
echo "started byobu session cvp-$NAME (log: logs/$NAME.log)"
