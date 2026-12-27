#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
backend="${1:-cu121}"

case "$backend" in
    cu121|cpu) ;;
    -h|--help)
        echo "Usage: bash setup_env.sh [cu121|cpu]"
        exit 0
        ;;
    *)
        echo "Usage: bash setup_env.sh [cu121|cpu]" >&2
        exit 2
        ;;
esac

python_bin="${PYTHON_BIN:-python3.10}"
"$python_bin" -c 'import platform, sys; sys.exit(0 if sys.platform == "linux" and platform.machine() == "x86_64" and sys.version_info[:2] in {(3, 10), (3, 11)} else "Use 64-bit x86 Linux (or WSL2) with Python 3.10 or 3.11.")'

venv="${RLHGNN_VENV:-.venv-rlhgnn-$backend}"
"$python_bin" -m venv "$venv"
python="$venv/bin/python"

"$python" -m pip install --index-url "https://download.pytorch.org/whl/$backend" \
    "torch==2.4.0+$backend" "torchvision==0.19.0+$backend"

dgl_version="2.4.0"
dgl_index="https://data.dgl.ai/wheels/torch-2.4/repo.html"
if [[ "$backend" == cu121 ]]; then
    dgl_version="2.4.0+cu121"
    dgl_index="https://data.dgl.ai/wheels/torch-2.4/cu121/repo.html"
fi
"$python" -m pip install \
    --find-links "$dgl_index" \
    "torch==2.4.0+$backend" "dgl==$dgl_version" -r requirements.txt
"$python" -m pip check

DGLBACKEND=pytorch "$python" - "$backend" <<'PY'
import sys

import dgl
import gymnasium
import matplotlib.pyplot
import numpy
import pandas
import scipy
import sklearn
import torch
import torchvision
import tqdm
from dgl.dataloading import GraphDataLoader
from imblearn.metrics import geometric_mean_score
from pm4py.objects.ocel.importer.jsonocel import importer
from pm4py.objects.ocel.util import flattening
from stable_baselines3 import PPO
import model.model

use_cuda = sys.argv[1] == "cu121"
if use_cuda and not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check the NVIDIA driver and GPU access.")

device = torch.device("cuda:0" if use_cuda else "cpu")
graph = dgl.graph(([0], [1])).to(device)
graph.ndata["x"] = torch.ones((2, 1), device=device)
assert dgl.max_nodes(graph, "x").item() == 1
print(f"PyTorch {torch.__version__}, DGL {dgl.__version__}, device {device}")
PY

printf 'Environment ready. Use %s to run the project.\n' "$python"
