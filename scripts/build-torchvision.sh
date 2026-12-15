#!/bin/zsh
# Build torchvision 0.22.1 (must match torch 2.7.1) against the self-built torch. Needs the torch wheel installed in the build venv.
# Result: ~/pytorch-intel/vision/dist/torchvision-0.22.1-*.whl
set -e
cd ~/pytorch-intel
VENV=~/pytorch-intel/venv
uv pip install -p $VENV/bin/python ~/pytorch-intel/pytorch27/dist/torch-2.7.1-*.whl
# setuptools>=81 removed pkg_resources, which torchvision's setup.py imports
uv pip install -p $VENV/bin/python "setuptools<81" wheel pillow
[ -d vision ] || git clone --depth 1 -b v0.22.1 https://github.com/pytorch/vision.git vision
cd vision
MACOSX_DEPLOYMENT_TARGET=15.0 CXXFLAGS="-Wno-error" FORCE_CUDA=0 BUILD_VERSION=0.22.1 $VENV/bin/python setup.py bdist_wheel
ls dist
