# Installation

We recommend that users follow our best practices to install MMPose. However, the whole process is highly customizable. See [Customize Installation](#customize-installation) section for more information.

- [Installation](#installation)
  - [Python 3.13+ and PyTorch 2.10+ (turbo-2026 branch)](#python-313-and-pytorch-210-turbo-2026-branch)
    - [Before you start](#before-you-start)
    - [Option A: Conda environment](#option-a-conda-environment)
    - [Option B: uv environment](#option-b-uv-environment)
    - [Option C: Docker](#option-c-docker)
    - [Check the installation](#check-the-installation)
    - [CPU only](#cpu-only)
    - [Common problems](#common-problems)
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

## Python 3.13+ and PyTorch 2.10+ (turbo-2026 branch)

The `turbo-2026` branch is the `optimize-2026` branch, which is the
`modernize-2026` branch plus changes that make training faster and use less
GPU memory, with a second round of such changes (see
[Training speed and memory](./user_guides/train_and_test.md#training-speed-and-memory)).
It runs on Python 3.13 and 3.14, PyTorch 2.10 to 2.15, CUDA 13, NumPy 2,
OpenCV 5 and albumentations 1.3 or 2.x. The released MMEngine, MMCV,
MMDetection, MMPretrain and xtcocotools packages do not support this stack,
and MMCV publishes no wheels for it, so these are built from source: MMEngine
from its `turbo-2026` branch and MMCV from its `optimize-2026` branch, which
hold their part of the training changes, and MMDetection, MMPretrain and xtcocotools from their
`modernize-2026` branches. The sections further down describe the older stack
and do not apply to this branch.

Tested combinations (Linux, RTX 3090):

| Python | PyTorch | torchvision | CUDA |
| ------ | ------- | ----------- | ---- |
| 3.13   | 2.15.0  | 0.29.2      | 13.4 |
| 3.13   | 2.10.0  | 0.25.0      | 13.0 |
| 3.14   | 2.15.0  | 0.29.2      | 13.4 |

There are three ways to set it up; pick one:

- [Conda](#option-a-conda-environment): an environment managed by Conda.
  Conda can also provide the CUDA toolkit, so nothing has to be installed
  system-wide.
- [uv](#option-b-uv-environment): a virtual environment inside the MMPose
  folder, managed by [uv](https://docs.astral.sh/uv/). Needs a CUDA toolkit
  installed on the system.
- [Docker](#option-c-docker): an image with everything built in. Only Docker
  and the NVIDIA driver are needed on the host.

All three run the same steps: install PyTorch, build the OpenMMLab
dependencies from source, then install MMPose.

### Before you start

- **Operating system:** Linux, or Windows through WSL2. The steps were tested
  on Ubuntu under WSL2. macOS and native Windows were not tested.

- **GPU and driver:** an NVIDIA GPU of compute capability 7.5 or newer
  (Turing, RTX 20 series, and later; CUDA 13 no longer supports older GPUs)
  and an NVIDIA driver for CUDA 13 (release 580 or newer). `nvidia-smi`
  shows the driver and the newest CUDA version it supports in its header:

  ```shell
  nvidia-smi
  nvidia-smi --query-gpu=name,compute_cap --format=csv
  ```

  Under WSL2, install the driver on Windows only; do not install a Linux
  driver inside WSL.

- **Tools:** `git`, and for the Conda and uv options a C++ compiler
  (`sudo apt install build-essential` on Ubuntu). The Docker image has both.

- **Time and disk:** compiling MMCV's CUDA operators takes 10 to 30 minutes
  for one GPU architecture and longer for several. The environment needs
  about 6 GB (Conda with its CUDA toolkit about 12 GB) and the Docker image
  about 24 GB.

Which GPU architectures MMCV compiles for is set by `TORCH_CUDA_ARCH_LIST`.
Use your GPU's compute capability from the `nvidia-smi` command above, for
example:

| GPU                                   | `TORCH_CUDA_ARCH_LIST` |
| ------------------------------------- | ---------------------- |
| RTX 20 series, T4                     | `7.5`                  |
| A100                                  | `8.0`                  |
| RTX 30 series, A6000                  | `8.6`                  |
| RTX 40 series, L4, L40                | `8.9`                  |
| H100, H200                            | `9.0`                  |
| B200                                  | `10.0`                 |
| RTX 50 series, RTX PRO 6000 Blackwell | `12.0`                 |

Several values separated by spaces, such as `"8.6 8.9"`, build for each of
those GPUs. Without the variable, MMCV builds for the GPU it finds.

### Option A: Conda environment

**Step A1.** Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
if you do not have Conda, then create and activate an environment:

```shell
conda create --name mmpose python=3.13 -y
conda activate mmpose
```

Python 3.14 works the same way (`python=3.14`).

**Step A2.** Get a CUDA 13 toolkit for compiling MMCV. Its major version must
match PyTorch's CUDA version (13); a different minor version also works
(tested: toolkit 13.5 with PyTorch built for 13.4). Either install it into
the environment with Conda:

```shell
conda install -y cuda-toolkit=13.4
export CUDA_HOME=$CONDA_PREFIX
```

or use a toolkit already installed on the system, for example from
[NVIDIA's CUDA downloads](https://developer.nvidia.com/cuda-downloads)
(on WSL2 pick "WSL-Ubuntu", which comes without a driver):

```shell
export CUDA_HOME=/usr/local/cuda-13.4   # or wherever your toolkit is
export PATH=$CUDA_HOME/bin:$PATH
```

Check that the right compiler is found with `nvcc --version`. The Conda
toolkit also installs Conda's GCC into the environment, which is then used
for compiling.

**Step A3.** Install PyTorch and torchvision built for CUDA 13 (other versions:
[pytorch.org](https://pytorch.org/get-started/locally/)):

```shell
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The last line should print `2.15.0+cu134 13.4 True`.

**Step A4.** Set the GPU architecture (see the table above) and build the
OpenMMLab dependencies:

```shell
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8                    # parallel compile jobs; lower it if memory runs out

pip install -U pip setuptools wheel ninja cython numpy opencv-python-headless
pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@turbo-2026"
FORCE_CUDA=1 pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
pip install --no-build-isolation "xtcocotools @ git+https://github.com/yiluzhou/xtcocoapi.git@modernize-2026"
pip install --no-build-isolation "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026" \
    "mmpretrain @ git+https://github.com/yiluzhou/mmpretrain.git@modernize-2026"
```

`--no-build-isolation` builds each package against the PyTorch and NumPy that
are already installed, instead of downloading fresh copies for the build.
`FORCE_CUDA=1` makes MMCV compile its CUDA operators even when no GPU is
visible during the build. `mmdet` is needed for the person detector in the
top-down demos and `mmpretrain` for some backbones; skip them if you do not
need either.

**Step A5.** Install MMPose from source:

```shell
git clone -b turbo-2026 https://github.com/yiluzhou/mmpose.git
cd mmpose
pip install --no-build-isolation -v -e .
pip install -r requirements/albu.txt   # optional: Albumentation transform
```

`-e` installs MMPose in editable mode: Python loads MMPose from this
folder, so changes to the code take effect without reinstalling (see
[Edit MMPose and train from your own folder](#edit-mmpose-and-train-from-your-own-folder)).
`--no-build-isolation` lets
the install see the OpenCV package that is already present, so it does not
add `opencv-python` next to `opencv-python-headless` (both write the same
`cv2` files).

Then [verify the installation](#check-the-installation). When you open a new
terminal later, `conda activate mmpose` is all that is needed; `CUDA_HOME`
and `TORCH_CUDA_ARCH_LIST` only matter while building.

### Option B: uv environment

**Step B1.** Install uv (see
[uv's installation guide](https://docs.astral.sh/uv/getting-started/installation/)
for other ways):

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Step B2.** Install a CUDA 13 toolkit on the system, for example from
[NVIDIA's CUDA downloads](https://developer.nvidia.com/cuda-downloads)
(on WSL2 pick "WSL-Ubuntu"), and point `CUDA_HOME` at it. Its major version
must match PyTorch's CUDA version (13); a different minor version also works
(tested: toolkit 13.5 with PyTorch built for 13.4).

```shell
export CUDA_HOME=/usr/local/cuda-13.4   # or wherever your toolkit is
export PATH=$CUDA_HOME/bin:$PATH
nvcc --version
```

**Step B3.** Clone MMPose and create a virtual environment in it. uv downloads
Python 3.13 if it is not installed.

```shell
git clone -b turbo-2026 https://github.com/yiluzhou/mmpose.git
cd mmpose
uv venv --python 3.13
source .venv/bin/activate
```

**Step B4.** Install PyTorch and torchvision built for CUDA 13:

```shell
uv pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

The last line should print `2.15.0+cu134 13.4 True`.

**Step B5.** Set the GPU architecture (see the table above) and build the
OpenMMLab dependencies. The build tools are installed first because
`--no-build-isolation` builds with the packages in the environment:

```shell
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU
export MAX_JOBS=8                    # parallel compile jobs; lower it if memory runs out

uv pip install setuptools wheel ninja cython numpy opencv-python-headless
uv pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@turbo-2026"
FORCE_CUDA=1 uv pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
uv pip install --no-build-isolation "xtcocotools @ git+https://github.com/yiluzhou/xtcocoapi.git@modernize-2026"
uv pip install --no-build-isolation "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026" \
    "mmpretrain @ git+https://github.com/yiluzhou/mmpretrain.git@modernize-2026"
```

**Step B6.** Install MMPose from the cloned folder:

```shell
uv pip install --no-build-isolation -e .
uv pip install -r requirements/albu.txt   # optional: Albumentation transform
```

As in Step A5, this is an editable install: changes to the code in this
folder take effect without reinstalling.

Then [verify the installation](#check-the-installation). Later, run
`source .venv/bin/activate` in the `mmpose` folder to use the environment.
Use `uv pip`, not `pip`, to add packages: uv environments do not include pip.
`uv sync` and `uv run` are not supported, because MMPose has no uv project
file.

### Option C: Docker

**Step C1.** Install Docker Engine 19.03 or newer
([guide](https://docs.docker.com/engine/install/)) and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
which lets containers use the GPU. On Ubuntu, including Docker Engine inside
WSL2:

```shell
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Docker Desktop for Windows already supports GPUs through WSL2 and does not
need the toolkit. Check that containers can see the GPU:

```shell
docker run --rm --gpus all ubuntu nvidia-smi -L
```

It should list your GPU. If it fails with `could not select device driver ""`, the toolkit is not installed or Docker was not restarted.

**Step C2.** Build the image. The [Dockerfile](https://github.com/yiluzhou/mmpose/blob/turbo-2026/docker/Dockerfile) starts
from the official PyTorch image (PyTorch 2.15.0, CUDA 13.4, cuDNN 9, Python
3.12), clones the branches named above and builds everything inside the
image, so a local MMPose clone is only needed for the Dockerfile itself:

```shell
git clone -b turbo-2026 https://github.com/yiluzhou/mmpose.git
cd mmpose
docker build -t mmpose --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/
```

Build arguments, each passed as `--build-arg NAME=value`:

| Argument               | Default                             | Meaning                                                                                            |
| ---------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| `TORCH_CUDA_ARCH_LIST` | `7.5 8.0 8.6 8.9 9.0 10.0 12.0+PTX` | GPUs to compile for. One value builds much faster; the default runs on every CUDA 13 GPU.          |
| `PYTORCH`, `CUDA`      | `2.15.0`, `13.4`                    | Base image `pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn9-devel`, for example `2.10.0` and `13.0`. |
| `FORK`                 | `https://github.com/yiluzhou`       | Where the MMPose and OpenMMLab repositories are cloned from.                                       |
| `MMPOSE_BRANCH`        | `turbo-2026`                        | Branch of MMPose.                                                                                  |
| `ENGINE_BRANCH`        | `turbo-2026`                        | Branch of MMEngine.                                                                                |
| `OPT_BRANCH`           | `optimize-2026`                     | Branch of MMCV.                                                                                    |
| `BRANCH`               | `modernize-2026`                    | Branch of xtcocotools, MMDetection and MMPretrain.                                                 |

The image is built from the branches on GitHub, not from your local files;
rebuild with `--no-cache` to pick up new commits.

**Step C3.** Start a container with the GPU, your datasets and a folder for
results:

```shell
docker run --gpus all --shm-size=8g -it \
    -v /path/to/datasets:/mmpose/data \
    -v $PWD/work_dirs:/mmpose/work_dirs \
    mmpose
```

- `/path/to/datasets` is your folder with the datasets, laid out as in
  [dataset preparation](./dataset_zoo/2d_body_keypoint.md) (for example
  `coco/annotations` and `coco/train2017`). It appears as `data/` in the
  MMPose folder, where the configs look for it.
- `work_dirs` receives checkpoints, logs and other outputs. Files written
  from the container belong to `root`; run
  `sudo chown -R $USER work_dirs` to take them over.
- `--shm-size=8g` gives the data loader workers enough shared memory;
  without it, training with several workers can fail with a bus error or a killed `DataLoader` worker.
- Add `-v $HOME/.cache/torch:/root/.cache/torch` to keep downloaded
  checkpoints between containers.

The container opens a shell in `/mmpose`, where you run the commands in
[Check the installation](#check-the-installation) and the
[training and testing tools](./user_guides/train_and_test.md), for example:

```shell
python tools/train.py configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py
bash tools/dist_train.sh configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py 2
```

If `docker` needs `sudo` on your machine, either prefix the commands with
`sudo` or add yourself to the `docker` group
(`sudo usermod -aG docker $USER`, then log in again).

### Check the installation

Run a pretrained model on a test image from the `mmpose` folder (in Docker,
inside the container):

```shell
python -c "import torch, mmcv, mmpose; from mmcv.ops import get_compiling_cuda_version; print(torch.__version__, torch.cuda.is_available(), mmcv.__version__, mmpose.__version__, get_compiling_cuda_version())"
wget https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth
python demo/image_demo.py tests/data/coco/000000000785.jpg \
    configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w48_8xb32-210e_coco-256x192.py \
    td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth \
    --out-file vis_results.jpg --draw-heatmap
```

The first line should print something like
`2.15.0+cu134 True 2.2.0 1.3.2 13.4`; the last number is the version of
the CUDA toolkit MMCV's operators were compiled with, and `not available` there means they
were built for CPU only. `vis_results.jpg` should show the skier's keypoints
and heatmaps, as in [Verify the installation](#verify-the-installation). In
Docker, write it to `work_dirs/vis_results.jpg` to see it on the host.

Do not install `openmim` for `mim download`: it does not run on Python 3.12
or newer and downgrades `setuptools` and other packages.

To run the unit tests as well (5 to 10 minutes on a GPU):

```shell
pip install -r requirements/tests.txt -r requirements/poseval.txt   # with uv: uv pip install
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt   # already set in Docker
python -m pytest tests/
```

All tests should pass, apart from a few that are skipped (such as the
`openmim` one).

### Edit MMPose and train from your own folder

To change MMPose itself (add a data augmentation, a model, a loss) and train
with your changes, keep a clone of MMPose, for example in your project
folder, and install it in editable mode. Python then loads MMPose from the
clone, so every change to its code takes effect the next time you start
training; there is nothing to reinstall. Only MMPose needs to be installed
this way; MMEngine, MMCV and the other dependencies stay as installed above.

```text
my_project/
├── mmpose/            # your clone of MMPose, edited as you like
├── my_config.py       # your configs
└── data/              # your datasets (or a link to them)
```

**1. Install the clone in editable mode.** Steps A5 and B6 above already
do this for the clone they create. For a clone in another place, activate
the environment and install it from there:

```shell
cd my_project
git clone -b turbo-2026 https://github.com/yiluzhou/mmpose.git
pip install --no-build-isolation -e mmpose
# in a uv environment:
# uv pip install --no-build-isolation -e mmpose
```

This replaces any MMPose installed in the environment before, editable or
not. An environment holds one MMPose: to work on two clones at the same
time, use one environment for each. Check which copy Python loads:

```shell
cd ~   # any folder except my_project, see below
python -c "import mmpose; print(mmpose.__file__)"
# /home/me/my_project/mmpose/mmpose/__init__.py
```

Import MMPose in Python started outside `my_project`, the folder that
directly contains the clone. Started in `my_project` (`python -c ...`, the
interactive prompt, or a script saved in `my_project`), Python takes the
clone's top-level `mmpose` folder for the package: `mmpose.__file__`
prints `None` and MMPose does not work. The tools are not affected:
`python mmpose/tools/train.py` works from `my_project`, because Python looks
for packages in the script's folder, not in the current one. To also run
your own scripts in `my_project`, install the clone with
`pip install --no-build-isolation -e mmpose --config-settings editable_mode=compat`
instead, which puts the clone's folder on Python's path.

**2. Change the code.** Edits to existing files take effect directly. A new
module has to be imported somewhere so that its classes are registered,
usually in the `__init__.py` of its folder. For example, a new
transform in `mmpose/mmpose/datasets/transforms/my_transforms.py`:

```python
from mmcv.transforms import BaseTransform

from mmpose.registry import TRANSFORMS


@TRANSFORMS.register_module()
class MyTransform(BaseTransform):

    def transform(self, results):
        ...
        return results
```

and in `mmpose/mmpose/datasets/transforms/__init__.py`, add
`from .my_transforms import MyTransform` and `'MyTransform'` to `__all__`.
Configs can then use `dict(type='MyTransform')`. Without the import,
training fails with a `KeyError` saying that `MyTransform` is not in the
transform registry.

**3. Train.** Run the clone's tools from your folder:

```shell
cd my_project
python mmpose/tools/train.py my_config.py
# or with the full path, from any folder:
python /home/me/my_project/mmpose/tools/train.py my_config.py
```

- `_base_` paths in a config are relative to the config file, so
  `my_project/my_config.py` can start from a config of the clone:
  `_base_ = ['mmpose/configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_coco-256x192.py']`.
- Dataset paths such as `data_root='data/coco/'`, and the default output
  folder `work_dirs/<config name>`, are relative to the folder you run the
  command in (`my_project` above), not to the clone.
- Running `python /path/to/mmpose/tools/train.py` does not by itself make
  Python use that clone: Python loads the MMPose that is installed in the
  environment. If MMPose was installed without `-e` (for example from a
  `git+https://` URL), your changes are ignored until you install the
  clone as in step 1.

Reinstall (step 1 again) only after moving or renaming the clone's folder
or changing `setup.py` or the `requirements/` files; `git pull` and
switching branches need no reinstall.

**Docker.** The image installs MMPose in editable mode from `/mmpose`.
Mount your clone over it, and the container uses your code:

```shell
docker run --gpus all --shm-size=8g -it \
    -v /path/to/my_project/mmpose:/mmpose \
    -v /path/to/datasets:/mmpose/data \
    -v /path/to/my_project:/project \
    mmpose
# inside the container
python tools/train.py /project/my_config.py --work-dir /project/work_dirs/my_config
```

Training works with that alone. The inferencer's model aliases (such as
`MMPoseInferencer('human')`) also need the links that the install creates in
the clone; run `pip install --no-deps --no-build-isolation -e .` once in the
container to make them. The links then belong to `root` on the host.

### CPU only

Leave out the CUDA toolkit, `FORCE_CUDA` and `TORCH_CUDA_ARCH_LIST`, and
install the CPU build of PyTorch:

```shell
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
```

MMCV then builds CPU operators only, which takes a few minutes. Training and
inference run on the CPU; pass `--device cpu` to the demos.

### Common problems

| Problem                                                                                    | Fix                                                                                                            |
| ------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'torch'` while building mmcv, mmdet or xtcocotools   | Add `--no-build-isolation`, and install PyTorch first.                                                         |
| `The detected CUDA version (12.x) mismatches the version that was used to compile PyTorch` | `CUDA_HOME` points to a CUDA 12 toolkit. Point it at a CUDA 13 toolkit and put its `bin` first in `PATH`.      |
| `nvcc fatal : Unsupported gpu architecture 'compute_70'` or similar                        | CUDA 13 cannot compile for GPUs older than compute capability 7.5. Remove those from `TORCH_CUDA_ARCH_LIST`.   |
| The compiler is killed, or the machine runs out of memory, while building mmcv             | Lower `MAX_JOBS`, for example `MAX_JOBS=4`.                                                                    |
| `no kernel image is available for execution on the device`                                 | MMCV was built for another GPU. Rebuild it with your GPU in `TORCH_CUDA_ARCH_LIST`, adding `--force-reinstall --no-deps`. |
| `error: externally-managed-environment`                                                    | pip is installing into the system Python. Activate your Conda or uv environment first.                         |
| Reading an `https://` video fails with `certificate verify failed`                         | The FFmpeg in the OpenCV wheel looks for certificates elsewhere: `export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` (Debian and Ubuntu). |
| `module 'pkgutil' has no attribute 'ImpImporter'` from `mim`                               | `openmim` does not support Python 3.12+. Uninstall it, reinstall `setuptools` with `pip install -U setuptools`, and download checkpoints with `wget` or by passing their URL to the demo or config. |
| `docker: Error response from daemon: could not select device driver ""`                    | Install the NVIDIA Container Toolkit and restart Docker (Step C1).                                             |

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

See [Option C: Docker](#option-c-docker) above for building and running the
image of the `turbo-2026` branch.

## Trouble shooting

If you have some issues during the installation, please first view the [FAQ](./faq.md) page.
You may [open an issue](https://github.com/open-mmlab/mmpose/issues/new/choose) on GitHub if no solution is found.
