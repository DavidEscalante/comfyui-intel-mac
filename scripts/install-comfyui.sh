#!/bin/zsh
# Install ComfyUI into ~/ComfyUI using the self-built torch/torchvision wheels, add the MPS fix and launcher.
# Usage: install-comfyui.sh [dir-with-wheels]   (default: look in ~/pytorch-intel/*/dist, then the given dir)
set -e
SKILL=${0:A:h}
WHEELDIR=${1:-}
TORCH=$(ls ~/pytorch-intel/pytorch27/dist/torch-2.7.1-*.whl $WHEELDIR/torch-2.7.1-*.whl 2>/dev/null | head -1)
TV=$(ls ~/pytorch-intel/vision/dist/torchvision-0.22.1-*.whl $WHEELDIR/torchvision-0.22.1-*.whl 2>/dev/null | head -1)
[ -n "$TORCH" ] && [ -n "$TV" ] || { echo "wheels not found: build them first (build-torch.sh, build-torchvision.sh) or pass a dir containing them"; exit 1; }
echo "torch: $TORCH"; echo "torchvision: $TV"

[ -d ~/ComfyUI ] || git clone --depth 1 https://github.com/comfy-org/ComfyUI.git ~/ComfyUI
cd ~/ComfyUI
uv venv -p 3.11 --allow-existing venv
uv pip install -p venv/bin/python numpy "$TORCH" "$TV"
# Install ComfyUI's requirements WITHOUT torch/torchvision/torchaudio (they would replace our build) and without
# comfy-angle (no Intel-Mac wheel; only needed by the optional GLSL node).
grep -v -i -E '^(torch|torchvision|torchaudio|comfy-angle)\b' requirements.txt > /tmp/comfy-req-notorch.txt
uv pip install -p venv/bin/python -r /tmp/comfy-req-notorch.txt

cp $SKILL/mps_fix.py ~/ComfyUI/mps_fix.py
cp $SKILL/run.sh ~/ComfyUI/run.sh && chmod +x ~/ComfyUI/run.sh

# Also load the fix from ComfyUI's startup hook: ComfyUI-Manager's restart re-runs plain main.py, skipping run.sh.
mkdir -p ~/ComfyUI/custom_nodes/mps_fix_loader
print 'import mps_fix  # noqa: F401  (see ~/ComfyUI/mps_fix.py)' > ~/ComfyUI/custom_nodes/mps_fix_loader/prestartup_script.py
print 'NODE_CLASS_MAPPINGS = {}' > ~/ComfyUI/custom_nodes/mps_fix_loader/__init__.py

venv/bin/python -c "import torch,torchvision;print('torch',torch.__version__,'tv',torchvision.__version__,'mps',torch.backends.mps.is_available())"
echo "Installed. Put checkpoints in ~/ComfyUI/models/checkpoints, then run ~/ComfyUI/run.sh and open http://127.0.0.1:8188"
