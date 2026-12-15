#!/bin/zsh
# Install AUTOMATIC1111 Stable Diffusion WebUI (dev branch) on an Intel Mac with an AMD GPU, using the OFFICIAL
# torch 2.2.2 / torchvision 0.17.2 wheels (no source build needed) in a Python 3.10 venv, plus the F.linear fix.
# Usage: install-webui.sh            -> installs into ~/stable-diffusion-webui
# Needs: git, uv. Then put checkpoints in ~/stable-diffusion-webui/models/Stable-diffusion and run ./run.sh
set -e
HERE=${0:A:h}
DIR=~/stable-diffusion-webui
[ -d $DIR ] || git clone --depth 1 -b dev https://github.com/AUTOMATIC1111/stable-diffusion-webui.git $DIR
cd $DIR
uv venv --seed -p 3.10 --allow-existing venv
uv pip install -p venv/bin/python "torch==2.2.2" "torchvision==0.17.2" "numpy<2"
cp $HERE/mps_linear_fix.py $HERE/run.sh $HERE/test-txt2img.py $HERE/test-mps-ops.py .
chmod +x run.sh
# let the WebUI install its own requirements and clone its helper repos, then exit
export PYTORCH_ENABLE_MPS_FALLBACK=1
venv/bin/python launch.py --skip-torch-cuda-test --upcast-sampling --no-half-vae --use-cpu interrogate --exit
echo "Installed. Add checkpoints to $DIR/models/Stable-diffusion, run $DIR/run.sh, open http://127.0.0.1:7860"
echo "Verify: $DIR/run.sh --api &  then  python3 $DIR/test-txt2img.py out.png  and LOOK at out.png (noise = fix not loaded)"
