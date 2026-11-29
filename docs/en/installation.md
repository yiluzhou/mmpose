# Installation

We recommend that users follow our best practices to install MMPose. However, the whole process is highly customizable. See [Customize Installation](#customize-installation) section for more information.

- [Installation](#installation)
  - [Python 3.13+ and PyTorch 2.10+ (modernize-2026 branch)](#python-313-and-pytorch-210-modernize-2026-branch)
  - [Prerequisites](#prerequisites)
  - [Best Practices](#best-practices)
    - [Build MMPose from source](#build-mmpose-from-source)
    - [Install as a Python package](#install-as-a-python-package)
  - [Customize Installation](#customize-installation)
    - [CUDA versions](#cuda-versions)
    - [Install MMEngine without MIM](#install-mmengine-without-mim)
    - [Install MMCV without MIM](#install-mmcv-without-mim)
    - [Install on CPU-only platforms](#install-on-cpu-only-platforms)
    - [Install on Google Colab](#install-on-google-colab)
    - [Using MMPose with Docker](#using-mmpose-with-docker)
  - [Verify the installation](#verify-the-installation)
  - [Trouble shooting](#trouble-shooting)

<!-- TOC -->

## Python 3.13+ and PyTorch 2.10+ (modernize-2026 branch)

The `modernize-2026` branch runs on Python 3.13 and 3.14, PyTorch 2.10 to
2.15, CUDA 13, NumPy 2, OpenCV 5 and albumentations 1.3 or 2.x. The released
MMEngine, MMCV, MMDetection, MMPretrain and xtcocotools packages do not
support this stack, and MMCV publishes no wheels for it, so these are built
from the matching `modernize-2026` branches. The sections further down
describe the older stack and do not apply to this branch.

Tested combinations (Linux, RTX 3090):

| Python | PyTorch | torchvision | CUDA |
| ------ | ------- | ----------- | ---- |
| 3.13   | 2.15.0  | 0.29.2      | 13.4 |
| 3.13   | 2.10.0  | 0.25.0      | 13.0 |
| 3.14   | 2.15.0  | 0.29.2      | 13.4 |

**Step 1.** Create an environment and install PyTorch for your CUDA version
(see [pytorch.org](https://pytorch.org/get-started/locally/)):

```shell
conda create --name mmpose python=3.13 -y
conda activate mmpose
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
```

**Step 2.** Point `CUDA_HOME` at a CUDA 13 toolkit, the same major version as
PyTorch's (`python -c "import torch; print(torch.version.cuda)"`); a newer
minor version also works (tested: toolkit 13.5 with PyTorch built for 13.4).
MMCV compiles its CUDA operators with it. To build for your GPU only, set its
compute capability:

```shell
export CUDA_HOME=/usr/local/cuda-13.4
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST="8.6"   # RTX 30 series; 8.9 for RTX 40, 12.0 for RTX 50
```

Without a CUDA toolkit, MMCV builds CPU operators only (see
[Install on CPU-only platforms](#install-on-cpu-only-platforms)).

**Step 3.** Build and install the OpenMMLab dependencies. Building MMCV takes
10 to 30 minutes.

```shell
pip install -U pip setuptools wheel ninja cython numpy opencv-python-headless
pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@modernize-2026"
FORCE_CUDA=1 pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@modernize-2026"
pip install --no-build-isolation "xtcocotools @ git+https://github.com/yiluzhou/xtcocoapi.git@modernize-2026"
pip install --no-build-isolation "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026" \
    "mmpretrain @ git+https://github.com/yiluzhou/mmpretrain.git@modernize-2026"
```

`.github/workflows/scripts/install_deps.sh` runs the same commands.

**Step 4.** Install MMPose:

```shell
git clone -b modernize-2026 https://github.com/yiluzhou/mmpose.git
cd mmpose
pip install --no-build-isolation -v -e .
pip install -r requirements/albu.txt   # optional: Albumentation transform
```

`--no-build-isolation` lets the install see the OpenCV package that is
already present, so it does not add `opencv-python` next to
`opencv-python-headless` (both write the same `cv2` files).

**Step 5.** Check the installation by running a pretrained model on a test
image. Do not install `openmim` for `mim download`: it does not run on Python
3.12 or newer and downgrades `setuptools` and other packages.

```shell
wget https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth
python demo/image_demo.py tests/data/coco/000000000785.jpg \
    configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w48_8xb32-210e_coco-256x192.py \
    td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth \
    --out-file vis_results.jpg --draw-heatmap
```

`vis_results.jpg` should show the skier's keypoints and heatmaps, as in
[Verify the installation](#verify-the-installation).

If reading a video from an `https://` URL fails with `certificate verify failed`, point the FFmpeg bundled with the OpenCV wheel at the system
certificates, for example `export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`
on Debian and Ubuntu.

## Prerequisites

In this section we demonstrate how to prepare an environment with PyTorch.

MMPose works on Linux, Windows and macOS. It requires Python 3.7+, CUDA 9.2+ and PyTorch 1.8+.

If you are experienced with PyTorch and have already installed it, you can skip this part and jump to the [MMPose Installation](#install-mmpose). Otherwise, you can follow these steps for the preparation.

**Step 0.** Download and install Miniconda from the [official website](https://docs.conda.io/en/latest/miniconda.html).

**Step 1.** Create a conda environment and activate it.

```shell
conda create --name openmmlab python=3.8 -y
conda activate openmmlab
```

**Step 2.** Install PyTorch following [official instructions](https://pytorch.org/get-started/locally/), e.g.

On GPU platforms:

```shell
conda install pytorch torchvision -c pytorch
```

```{warning}
This command will automatically install the latest version PyTorch and cudatoolkit, please check whether they match your environment.
```

On CPU platforms:

```shell
conda install pytorch torchvision cpuonly -c pytorch
```

**Step 3.** Install [MMEngine](https://github.com/open-mmlab/mmengine) and [MMCV](https://github.com/open-mmlab/mmcv/tree/2.x) using [MIM](https://github.com/open-mmlab/mim).

```shell
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.1"
```

Note that some of the demo scripts in MMPose require [MMDetection](https://github.com/open-mmlab/mmdetection) (mmdet)  for human detection. If you want to run these demo scripts with mmdet, you can easily install mmdet as a dependency by running:

```shell
mim install "mmdet>=3.1.0"
```

```{note}
Here are the version correspondences between mmdet, mmpose and mmcv:

- mmdet 2.x <=> mmpose 0.x <=> mmcv 1.x
- mmdet 3.x <=> mmpose 1.x <=> mmcv 2.x

If you encounter version incompatibility issues, please check the correspondence using `pip list | grep mm` and upgrade or downgrade the dependencies accordingly. Please note that `mmcv-full` is only for `mmcv 1.x`, so please uninstall it first, and then use `mim install mmcv` to install `mmcv 2.x`.
```

## Best Practices

### Build MMPose from source

To develop and run mmpose directly, install it from source:

```shell
git clone https://github.com/open-mmlab/mmpose.git
cd mmpose
pip install -r requirements.txt
pip install -v -e .
# "-v" means verbose, or more output
# "-e" means installing a project in editable mode,
# thus any local modifications made to the code will take effect without reinstallation.
```

### Install as a Python package

To use mmpose as a dependency or third-party package, install it with pip:

```shell
mim install "mmpose>=1.1.0"
```

## Verify the installation

To verify that MMPose is installed correctly, you can run an inference demo with the following steps.

**Step 1.** We need to download config and checkpoint files.

```shell
mim download mmpose --config td-hm_hrnet-w48_8xb32-210e_coco-256x192  --dest .
```

The downloading will take several seconds or more, depending on your network environment. When it is done, you will find two files `td-hm_hrnet-w48_8xb32-210e_coco-256x192.py` and `td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth` in your current folder.

**Step 2.** Run the inference demo.

Option (A). If you install mmpose from source, just run the following command under the folder `$MMPOSE`:

```shell
python demo/image_demo.py \
    tests/data/coco/000000000785.jpg \
    td-hm_hrnet-w48_8xb32-210e_coco-256x192.py \
    td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth \
    --out-file vis_results.jpg \
    --draw-heatmap
```

If everything goes fine, you will be able to get the following visualization result from `vis_results.jpg` in your current folder, which displays the predicted keypoints and heatmaps overlaid on the person in the image.

![image](https://user-images.githubusercontent.com/87690686/187824033-2cce0f55-034a-4127-82e2-52744178bc32.jpg)

Option (B). If you install mmpose with pip, open you python interpreter and copy & paste the following codes.

```python
from mmpose.apis import inference_topdown, init_model
from mmpose.utils import register_all_modules

register_all_modules()

config_file = 'td-hm_hrnet-w48_8xb32-210e_coco-256x192.py'
checkpoint_file = 'td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth'
model = init_model(config_file, checkpoint_file, device='cpu')  # or device='cuda:0'

# please prepare an image with person
results = inference_topdown(model, 'demo.jpg')
```

The `demo.jpg` can be downloaded from [Github](https://raw.githubusercontent.com/open-mmlab/mmpose/main/tests/data/coco/000000000785.jpg).

The inference results will be a list of `PoseDataSample`, and the predictions are in the `pred_instances`, indicating the detected keypoint locations and scores.

```{note}
MMCV version should match PyTorch version strictly. If you encounter the following issues:

- No module named 'mmcv.ops'
- No module named 'mmcv._ext'

It means that the current PyTorch version does not match the CUDA version. You can check the CUDA version using `nvidia-smi`, and it should match the `+cu1xx` in PyTorch version in `pip list | grep torch`. Otherwise, you need to uninstall PyTorch and reinstall it, then reinstall MMCV (the installation order **CAN NOT** be swapped).
```

## Customize Installation

### CUDA versions

When installing PyTorch, you need to specify the version of CUDA. If you are not clear on which to choose, follow our recommendations:

- For Ampere-based NVIDIA GPUs, such as GeForce 30 series and NVIDIA A100, CUDA 11 is a must.
- For older NVIDIA GPUs, CUDA 11 is backward compatible, but CUDA 10.2 offers better compatibility and is more lightweight.

Please make sure the GPU driver satisfies the minimum version requirements. See [this table](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html#cuda-major-component-versions__table-cuda-toolkit-driver-versions) for more information.

Installing CUDA runtime libraries is enough if you follow our best practices, because no CUDA code will be compiled locally. However if you hope to compile MMCV from source or develop other CUDA operators, you need to install the complete CUDA toolkit from NVIDIA's [website](https://developer.nvidia.com/cuda-downloads), and its version should match the CUDA version of PyTorch. i.e., the specified version of cudatoolkit in `conda install` command.

### Install MMEngine without MIM

To install MMEngine with pip instead of MIM, please follow [MMEngine installation guides](https://mmengine.readthedocs.io/zh_CN/latest/get_started/installation.html).

For example, you can install MMEngine by the following command.

```shell
pip install mmengine
```

### Install MMCV without MIM

MMCV contains C++ and CUDA extensions, thus depending on PyTorch in a complex way. MIM solves such dependencies automatically and makes the installation easier. However, it is not a must.

To install MMCV with pip instead of MIM, please follow [MMCV installation guides](https://mmcv.readthedocs.io/en/2.x/get_started/installation.html). This requires manually specifying a find-url based on PyTorch version and its CUDA version.

For example, the following command install mmcv built for PyTorch 1.10.x and CUDA 11.3.

```shell
pip install 'mmcv>=2.0.1' -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10/index.html
```

### Install on CPU-only platforms

MMPose can be built for CPU only environment. In CPU mode you can train, test or inference a model.

However, some functionalities are missing in this mode, usually GPU-compiled ops like `Deformable Convolution`. Most models in MMPose don't depend on these ops, but if you try to train/test/infer a model containing these ops, an error will be raised.

### Install on Google Colab

[Google Colab](https://colab.research.google.com/) usually has PyTorch installed,
thus we only need to install MMEngine, MMCV and MMPose with the following commands.

**Step 1.** Install [MMEngine](https://github.com/open-mmlab/mmengine) and [MMCV](https://github.com/open-mmlab/mmcv/tree/2.x) using [MIM](https://github.com/open-mmlab/mim).

```shell
!pip3 install openmim
!mim install mmengine
!mim install "mmcv>=2.0.1"
```

**Step 2.** Install MMPose from the source.

```shell
!git clone https://github.com/open-mmlab/mmpose.git
%cd mmpose
!pip install -e .
```

**Step 3.** Verification.

```python
import mmpose
print(mmpose.__version__)
# Example output: 1.1.0
```

```{note}
Note that within Jupyter, the exclamation mark `!` is used to call external executables and `%cd` is a [magic command](https://ipython.readthedocs.io/en/stable/interactive/magics.html#magic-cd) to change the current working directory of Python.
```

### Using MMPose with Docker

We provide a [Dockerfile](https://github.com/open-mmlab/mmpose/blob/master/docker/Dockerfile) to build an image. Ensure that your [docker version](https://docs.docker.com/engine/install/) >=19.03.

```shell
# build an image with PyTorch 2.15.0, CUDA 13.4 and cuDNN 9, with MMPose and
# its dependencies built from the modernize-2026 branches
docker build -t mmpose docker/
# other versions: any pytorch/pytorch devel image with CUDA 13, for example
docker build -t mmpose --build-arg PYTORCH=2.10.0 --build-arg CUDA=13.0 docker/
```

**Important:** Make sure you've installed the [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html#docker).

Run it with

```shell
docker run --gpus all --shm-size=8g -it -v {DATA_DIR}:/mmpose/data mmpose
```

`{DATA_DIR}` is your local folder containing all the datasets for mmpose.

```{note}
If you encounter the error message like `permission denied`, please add `sudo` at the start of the command and try it again.
```

## Trouble shooting

If you have some issues during the installation, please first view the [FAQ](./faq.md) page.
You may [open an issue](https://github.com/open-mmlab/mmpose/issues/new/choose) on GitHub if no solution is found.
