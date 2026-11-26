#!/usr/bin/env bash
# Create the conda env used by every script in this repo.
# Usage: bash scripts/setup_env.sh [env_name]
set -eo pipefail   # no -u: conda activate scripts use unset variables
ENV_NAME="${1:-tdap}"
cd "$(dirname "$0")/.."

if ! command -v conda >/dev/null 2>&1; then
    for p in "$HOME/anaconda3" "$HOME/miniconda3"; do
        [ -f "$p/etc/profile.d/conda.sh" ] && source "$p/etc/profile.d/conda.sh" && break
    done
fi
eval "$(conda shell.bash hook)"
if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
    conda create -y -n "$ENV_NAME" python=3.10
fi
conda activate "$ENV_NAME"

pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir --no-deps open_clip_torch==2.26.1 timm==1.0.9   # imported by DPE, never used

python - <<'EOF'
import torch, torchvision
print("torch", torch.__version__, "torchvision", torchvision.__version__)
print("cuda available:", torch.cuda.is_available(), "devices:", torch.cuda.device_count())
EOF
echo "env $ENV_NAME ready"
