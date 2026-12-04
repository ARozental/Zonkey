#!/bin/bash
# Prepare a fresh Linux GPU machine for training. Not yet tested on such a machine: check each step
# the first time.
#
#   scripts/cloud/setup.sh            run from the repository, with python3 >= 3.11 and the NVIDIA driver present
#
# 1. a virtual environment with the versions of requirements.txt (torch 2.15.0, pytorch-lightning 2.6.5)
# 2. the Wikipedia copy the training reads (wikimedia/wikipedia 20231101.en, about 19 GB on disk)
# Training then runs offline: scripts/train.py sets HF_DATASETS_OFFLINE=1.
set -e
VENV=${VENV:-$HOME/zonkey-venv}
python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -r "$(cd "$(dirname "$0")/../.." && pwd)/requirements.txt"
"$VENV/bin/python" - <<'PY'
import torch
print("torch", torch.__version__, "| GPUs:", torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
from datasets import load_dataset
import os
lang = os.environ.get("WIKI_LANG", "20231101.en")
ds = load_dataset("wikimedia/wikipedia", lang, split="train[:95%]")
held = load_dataset("wikimedia/wikipedia", lang, split="train[95%:]")
print(f"cached {lang}: training articles={len(ds):,}, held-out={len(held):,}")
PY
echo "done. Next: PYTHON=$VENV/bin/python scripts/calibrate_gpu.py ... then scripts/cloud/run_forever.sh"
