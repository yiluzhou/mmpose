#!/usr/bin/env bash
# Install MMPose's OpenMMLab dependencies: mmengine from the turbo-2026 and
# mmcv from the optimize-2026 branch (training speed and memory changes), xtcocotools,
# mmdetection and mmpretrain from the modernize-2026 branches.
#
# Upstream mmengine, mmcv, mmdetection, mmpretrain and xtcocotools have no
# releases for Python 3.13+, NumPy 2 and PyTorch 2.10+, so they are built from
# source. PyTorch and torchvision must already be installed. mmcv compiles its
# CUDA operators when CUDA is visible or FORCE_CUDA=1 is set (then CUDA_HOME
# must point to a CUDA toolkit matching PyTorch's CUDA version), and only CPU
# operators otherwise. Used by CI and docker/Dockerfile, and mirrors the
# commands in docs/en/installation.md.
#
#   FORK=https://github.com/<user> BRANCH=modernize-2026 \
#   ENGINE_BRANCH=turbo-2026 OPT_BRANCH=optimize-2026 bash install_deps.sh
set -euxo pipefail
FORK=${FORK:-https://github.com/yiluzhou}
BRANCH=${BRANCH:-modernize-2026}
ENGINE_BRANCH=${ENGINE_BRANCH:-turbo-2026}
OPT_BRANCH=${OPT_BRANCH:-optimize-2026}

python -m pip install -U pip setuptools wheel ninja cython numpy \
    opencv-python-headless
python -m pip install "mmengine @ git+${FORK}/mmengine.git@${ENGINE_BRANCH}"
python -m pip install --no-build-isolation -v \
    "mmcv @ git+${FORK}/mmcv.git@${OPT_BRANCH}"
python -m pip install --no-build-isolation \
    "xtcocotools @ git+${FORK}/xtcocoapi.git@${BRANCH}"
python -m pip install --no-build-isolation "mmdet @ git+${FORK}/mmdetection.git@${BRANCH}" \
    "mmpretrain @ git+${FORK}/mmpretrain.git@${BRANCH}"
