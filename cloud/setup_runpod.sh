#!/usr/bin/env bash
# One-command setup of the whole pipeline on a rented Linux GPU machine (RunPod "PyTorch" template, Ubuntu, CUDA 12).
# Usage on the pod:   bash <(curl -sL https://raw.githubusercontent.com/SilvanSal/kinematics/main/cloud/setup_runpod.sh)
# Then:               cd ~/kinematics && ./cloud/run_app.sh      (opens the app on port 8765, see cloud/README.md)
# NOT yet tested on a real pod (written 2026-12-14): read the output; every step prints what it does.
set -euo pipefail
ROOT=${ROOT:-$HOME/kinematics}
say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }

say "system packages (ffmpeg, git, node for yt-dlp)"
if command -v apt-get >/dev/null; then
  apt-get update -qq && apt-get install -y -qq git ffmpeg curl libgl1 libglib2.0-0 nodejs >/dev/null
fi
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

say "code"
[ -d "$ROOT/.git" ] || git clone -q https://github.com/SilvanSal/kinematics.git "$ROOT"
cd "$ROOT" && git pull -q
mkdir -p third_party models/mhr videos out data
[ -d third_party/sam-3d-body ] || git clone -q https://github.com/facebookresearch/sam-3d-body.git third_party/sam-3d-body
[ -d third_party/MHR ] || git clone -q https://github.com/facebookresearch/MHR.git third_party/MHR

say "main environment (Python 3.11, CUDA PyTorch, pipeline, SAM 3D Body dependencies)"
uv venv -q -p 3.11 .venv
. .venv/bin/activate
uv pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install -q -r requirements.txt
uv pip install -q roma termcolor scikit-learn pytorch-lightning yacs scikit-image einops timm dill pandas rich hydra-core \
  pyrootutils webdataset networkx==3.2.1 joblib appdirs loguru optree fvcore pycocotools huggingface_hub jsonlines decord psutil
deactivate

say "MHR environment (Python 3.12) for the 3D mesh export + MHR assets"
uv venv -q -p 3.12 .venv-mhr
uv pip install -q --python .venv-mhr/bin/python pymomentum-core numpy torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
uv pip install -q --python .venv-mhr/bin/python -e third_party/MHR
( cd models/mhr && ../../.venv-mhr/bin/mhr-download-assets ) || echo "!! MHR assets: run 'mhr-download-assets' in models/mhr by hand"

say "SAM 3D Body weights (gated on Hugging Face: needs your account, access already granted)"
if [ -n "${HF_TOKEN:-}" ]; then .venv/bin/hf auth login --token "$HF_TOKEN"; else .venv/bin/hf auth login; fi
.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('facebook/sam-3d-body-dinov3'))"

say "pose detector (YOLO11 pose, downloads on first use) + check"
.venv/bin/python - <<'PY'
from ultralytics import YOLO; YOLO("models/yolo11m-pose.pt" if __import__("os").path.exists("models/yolo11m-pose.pt") else "yolo11m-pose.pt")
import torch; print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
[ -f models/yolo11m-pose.pt ] || mv -f yolo11m-pose.pt models/ 2>/dev/null || true

say "done - start the app with:  ./cloud/run_app.sh"
