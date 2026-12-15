#!/bin/zsh
# Build PyTorch 2.7.1 (with MPS) from source for an Intel Mac. Produces ~/pytorch-intel/pytorch27/dist/torch-2.7.1-*.whl
# Takes roughly 20-60 min. Run in the background and log: nohup ./build-torch.sh > build.log 2>&1 &
# Needs: Xcode Command Line Tools, git, uv, python 3.11 available to uv. Full Xcode is NOT needed.
set -e
mkdir -p ~/pytorch-intel && cd ~/pytorch-intel
[ -d pytorch27 ] || git clone --recursive --depth 1 --shallow-submodules -b v2.7.1 https://github.com/pytorch/pytorch.git pytorch27
uv venv -p 3.11 --allow-existing venv
uv pip install -p venv/bin/python "numpy==2.0.2" pyyaml setuptools wheel packaging typing_extensions cmake ninja sympy filelock jinja2 fsspec networkx requests
cd pytorch27
# Build against numpy 2.x: the result works with numpy 1.x AND 2.x. A build against 1.x breaks ("Numpy is not
# available") as soon as a custom node upgrades numpy.
# Why each flag:
#  CMAKE_POLICY_VERSION_MINIMUM=3.5  CMake 4.x rejects PyTorch's vendored protobuf otherwise
#  USE_FBGEMM=0 + -Wno-error         Apple clang 21 turns a fbgemm warning into an error; fbgemm is only CPU quantization
#  USE_MPS=1                         the whole point (Metal shaders are compiled at runtime, so no `metal` tool needed with 2.7.1)
#  USE_MKLDNN/NNPACK/KINETO/DIST=0   fewer things that break on Intel macOS, none needed for ComfyUI
export CMAKE_POLICY_VERSION_MINIMUM=3.5 USE_FBGEMM=0 CXXFLAGS="-Wno-error -Wno-vla-cxx-extension" CFLAGS="-Wno-error" \
  USE_MPS=1 USE_DISTRIBUTED=0 BUILD_TEST=0 USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0 USE_NNPACK=0 USE_KINETO=0 USE_MKLDNN=0 \
  MAX_JOBS=$(sysctl -n hw.ncpu) CMAKE_PREFIX_PATH=$HOME/pytorch-intel/venv MACOSX_DEPLOYMENT_TARGET=15.0 \
  PYTORCH_BUILD_VERSION=2.7.1 PYTORCH_BUILD_NUMBER=1
# If you change any flag after a failed run, wipe the cache first: rm -rf build
~/pytorch-intel/venv/bin/python setup.py bdist_wheel
echo BUILD_DONE
