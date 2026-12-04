# Publish Model and Deployment

This chapter will introduce how to export and deploy models trained with MMPose. It includes the following sections:

- [Model Simplification](#model-simplification)
- [Deploy with MMDeploy (optimize-2026 branch)](#deploy-with-mmdeploy-optimize-2026-branch)
- [Deployment with MMDeploy](#deployment-with-mmdeploy)
  - [Introduction to MMDeploy](#introduction-to-mmdeploy)
  - [Supported Models](#supported-models)
  - [Installation](#installation)
  - [Model Conversion](#model-conversion)
    - [How to Find the Deployment Configuration File for an MMPose Model](#how-to-find-the-deployment-configuration-file-for-an-mmpose-model)
    - [RTMPose Model Export Example](#rtmpose-model-export-example)
    - [ONNX](#onnx)
    - [TensorRT](#tensorrt)
    - [Advanced Settings](#advanced-settings)
  - [Model Profiling](#model-profiling)
  - [Accuracy Validation](#accuracy-validation)

## Publish Model

By default, the checkpoint file saved during MMPose training contains all the information about the model, including the model structure, weights, optimizer states, etc. This information is redundant for model deployment. Therefore, we need to simplify the model. The simplified `.pth` file can even be less than half the size of the original.

MMPose provides the [tools/misc/publish_model.py](https://github.com/open-mmlab/mmpose/blob/dev-1.x/tools/misc/publish_model.py) script for model simplification, which can be used as follows:

```shell
python tools/misc/publish_model.py ${IN_FILE} ${OUT_FILE}
```

For example:

```shell
python tools/misc/publish_model.py ./epoch_10.pth ./epoch_10_publish.pth
```

The script will automatically simplify the model, save the simplified model to the specified path, and add a timestamp to the filename, for example, `./epoch_10_publish-21815b2c_20230726.pth`.

## Deploy with MMDeploy (optimize-2026 branch)

On this branch, use the `optimize-2026` branch of MMDeploy
([yiluzhou/mmdeploy](https://github.com/yiluzhou/mmdeploy/tree/optimize-2026)),
which runs on the same stack (Python 3.13+, PyTorch 2.10+, CUDA 13) with
ONNX Runtime 1.32 (on the CPU and with the CUDA execution provider) and
TensorRT 11.5, in FP32, FP16 and INT8. The released MMDeploy 1.3.1 does not
run on this stack. Its `optimize-2026` branch adds opt-in CUDA graphs, which make
TensorRT and ONNX Runtime on the GPU faster at batch 1 (see
[Faster inference](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/02-how-to-run/faster_inference.md)). The sections after this one describe the older stack.

MMPose has two scripts for it in `tools/deployment/`:

- `convert.py` converts a model: it picks MMDeploy's deploy config for the
  kind of model and the backend you choose, and runs MMDeploy's converter.
- `benchmark.py` compares the converted models with the PyTorch model: the
  speed of each, and how far their keypoints are from those of PyTorch.

### Supported models and backends

| Model kind                     | Examples                       | ONNX Runtime FP32 / FP16 | ONNX Runtime INT8 | TensorRT FP32 / FP16 | TensorRT INT8 | SDK |
| ------------------------------ | ------------------------------ | ------------------------ | ----------------- | -------------------- | ------------- | --- |
| Top-down, heatmap heads        | HRNet, ViTPose, SimpleBaseline | yes                      | yes               | yes                  | yes           | yes |
| Top-down, SimCC heads          | RTMPose, SimCC                 | yes                      | inaccurate        | yes                  | no            | yes |
| One-stage                      | RTMO                           | yes                      | not recommended   | yes                  | no            | no  |
| One-stage (not tested)         | YOLOX-Pose                     | FP32                     | no                | yes                  | no            | no  |
| Person detectors (MMDetection) | RTMDet                         | yes                      | inaccurate        | yes                  | not tested    | yes |

"Inaccurate": static INT8 loses much of the accuracy of models with
CSPNeXt backbones (RTMPose-m 72.3 instead of 77.3 AP, RTMDet-s 0 AP, from
MMDeploy's tables). Other bottom-up models (DEKR, associative embedding)
and 3D models are not supported by MMDeploy. "SDK" is MMDeploy's C/C++/Python inference library,
whose pre- and post-processing run in C++.

### Install MMDeploy

Install MMDeploy into the environment where MMPose is installed (see
[Installation](../installation.md)), so that it uses your MMPose, also an
editable clone. Building MMDeploy's custom operators needs a C++ compiler,
CMake, Ninja, `wget`, `unzip` and `zstd`, and its SDK also the OpenCV C++
library. On Ubuntu:

```shell
sudo apt install build-essential cmake ninja-build wget unzip zstd libopencv-dev
```

Without root rights, `pip install cmake ninja` and
`conda install -c conda-forge --override-channels zstd` give the tools.
Conda's OpenCV (`libopencv`) may not install into an environment created as
in the installation guide; then build without the SDK (the Python API and
the scripts below work without it), or set up MMDeploy in its own
environment as described below. With the environment active:

```shell
# ONNX Runtime and TensorRT for Python, and the FP16/INT8 converters
pip install onnx==1.23.2 onnxruntime-gpu==1.32.0 onnxconverter-common==1.16.0 \
    tensorrt-cu13==11.5.0.63 h5py
# CPU only, instead: pip install onnx==1.23.2 onnxruntime==1.32.0 onnxconverter-common==1.16.0 h5py

git clone -b optimize-2026 --recursive https://github.com/yiluzhou/mmdeploy.git
cd mmdeploy
```

Then build MMDeploy's custom operators, and the SDK if you want it, and
install the Python package, as described in MMDeploy's
[Build the custom operators and the SDK](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#build-the-custom-operators-and-the-sdk)
(on a CPU-only machine:
[CPU only](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#cpu-only),
from `get_backend_sdks.sh` on). In short, on a GPU machine:

```shell
PPLCV_CUDA_ARCHS="86" bash tools/scripts/get_backend_sdks.sh ort-gpu trt cudnn pplcv
# set the variables it prints (ONNXRUNTIME_DIR, TENSORRT_DIR, CUDNN_DIR, PPLCV_DIR
# and LD_LIBRARY_PATH), then build the operators and the SDK
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DMMDEPLOY_TARGET_DEVICES="cpu;cuda" -DMMDEPLOY_TARGET_BACKENDS="ort;trt" \
    -DONNXRUNTIME_DIR=$ONNXRUNTIME_DIR -DTENSORRT_DIR=$TENSORRT_DIR \
    -DCUDNN_DIR=$CUDNN_DIR -Dpplcv_DIR=$PPLCV_DIR/lib/cmake/ppl \
    -DMMDEPLOY_BUILD_SDK=ON -DMMDEPLOY_BUILD_SDK_PYTHON_API=ON \
    -DMMDEPLOY_BUILD_EXAMPLES=ON -DMMDEPLOY_CODEBASES="mmdet;mmpose" \
    -DPython_EXECUTABLE=$(which python)
cmake --build build -j 8 && cmake --install build
pip install --no-build-isolation -e .
export PYTHONPATH=$PWD/build/lib:$PYTHONPATH          # the SDK's Python API
export LD_LIBRARY_PATH=$PWD/build/lib:$LD_LIBRARY_PATH
export MMDEPLOY_DIR=$PWD                              # for MMPose's scripts
```

`86` is the compute capability of an RTX 30 series GPU; use your GPU's (see
the table in [Installation](../installation.md)). MMDeploy's own
installation (Conda, uv or Docker) also works: it installs MMPose from the
`modernize-2026` branch; to use your MMPose clone in it, run
`pip install --no-build-isolation -e /path/to/mmpose` afterwards.

Check it from the MMPose folder:

```shell
python -c "import mmdeploy, mmpose; print(mmdeploy.__file__, mmpose.__file__)"
python -c "import mmdeploy_runtime"   # only with the SDK
```

### Convert a model

```shell
python tools/deployment/convert.py \
    configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_aic-coco-256x192.py \
    https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-256x192-63eb25f7_20230126.pth \
    --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/rtmpose-m
```

| Target     | Backend model                                                  | Runs on  |
| ---------- | -------------------------------------------------------------- | -------- |
| `ort-fp32` | ONNX Runtime, FP32: the same results as PyTorch                | CPU, GPU |
| `ort-fp16` | ONNX Runtime, FP16 weights and compute: half the file size     | CPU, GPU |
| `ort-int8` | ONNX Runtime, static INT8, calibrated on 256 validation images | CPU      |
| `trt-fp32` | TensorRT engine, FP32                                          | GPU      |
| `trt-fp16` | TensorRT engine, FP16                                          | GPU      |
| `trt-int8` | TensorRT engine, INT8, calibrated as `ort-int8`                | GPU      |

Each target gets a folder in `--work-dir` with the backend model
(`end2end.onnx` or `end2end.engine`), the deploy config the script used
(`deploy_cfg.py`), the files of the SDK (`deploy.json`, `pipeline.json`,
`detail.json`), the conversion log, and `output_pytorch.jpg` and
`output_<backend>.jpg`, which show the keypoints of both on the test image.

- `--mmdeploy` (or the variable `MMDEPLOY_DIR`) is the MMDeploy folder;
  without it the script uses the folder of the installed `mmdeploy`.

- The checkpoint can be a file or a URL.

- TensorRT engines run only on the GPU model and the TensorRT version that
  built them: convert them on the machine that runs them. Building one takes
  1 to 4 minutes, an INT8 engine longer (calibration).

- INT8 targets calibrate on the model config's validation dataset, which
  must be there. The COCO configs use the boxes of a person detector
  (`person_detection_results/...json`); to calibrate on the ground-truth
  boxes instead, or on your own images, pass a config that changes the
  dataset, for example `calib.py`:

  ```python
  # calib.py in the MMPose folder
  _base_ = ['configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py']
  val_dataloader = dict(batch_size=1, dataset=dict(bbox_file=None))
  ```

  with `--calib-dataset-cfg calib.py`.

- `--deploy-cfg` uses one of your own deploy configs instead (with one
  target); see MMDeploy's [configs/mmpose](https://github.com/yiluzhou/mmdeploy/tree/optimize-2026/configs/mmpose)
  and [how to write a config](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/02-how-to-run/write_config.md).

The script runs MMDeploy's `tools/deploy.py`; the command it ran is at the
top of the conversion log, for example

```shell
python $MMDEPLOY_DIR/tools/deploy.py work_dirs/deploy/rtmpose-m/trt-fp16/deploy_cfg.py \
    configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_aic-coco-256x192.py \
    rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-256x192-63eb25f7_20230126.pth \
    tests/data/coco/000000000785.jpg \
    --work-dir work_dirs/deploy/rtmpose-m/trt-fp16 --device cuda --dump-info
```

**Top-down models need a person detector.** Convert one the same way, for
example the RTMDet-m person detector of RTMPose:

```shell
python tools/deployment/convert.py \
    projects/rtmpose/rtmdet/person/rtmdet_m_640-8xb32_coco-person.py \
    https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
    --targets trt-fp16 --work-dir work_dirs/deploy/rtmdet-m-person
```

### Run a converted model

With MMDeploy's Python API, which uses MMPose's pre- and post-processing:

```python
from mmdeploy.apis import inference_model

result = inference_model(
    model_cfg='configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_aic-coco-256x192.py',
    deploy_cfg='work_dirs/deploy/rtmpose-m/trt-fp16/deploy_cfg.py',
    backend_files=['work_dirs/deploy/rtmpose-m/trt-fp16/end2end.engine'],
    img='tests/data/coco/000000000785.jpg',
    device='cuda')
print(result[0].pred_instances.keypoints)   # a PoseDataSample, as in MMPose
```

The image is treated as one person box; for several people, run the
detector first and pass each box through the test pipeline, as
`mmpose.apis.inference_topdown` does.

To run with CUDA graphs, add `backend_config = dict(cuda_graph=True)`
to the deploy config (in `deploy_cfg.py`, or a config that has it as
`_base_`); they apply to the Python API (`inference_model`, `tools/test.py`),
not to the SDK.

With the SDK, without PyTorch at run time (C, C++, C# and Java have the
same API):

```python
import cv2
from mmdeploy_runtime import Detector, PoseDetector

img = cv2.imread('tests/data/coco/000000197388.jpg')
detector = Detector('work_dirs/deploy/rtmdet-m-person/trt-fp16', 'cuda', 0)
pose = PoseDetector('work_dirs/deploy/rtmpose-m/trt-fp16', 'cuda', 0)

bboxes, labels, _ = detector(img)
bboxes = bboxes[(labels == 0) & (bboxes[:, 4] > 0.5), :4]   # persons, score > 0.5
keypoints = pose(img, bboxes)   # (persons, keypoints, 3): x, y, score
```

MMDeploy's demos do the same from the command line, also on videos with
tracking: `python $MMDEPLOY_DIR/demo/python/det_pose.py`,
`demo/python/pose_tracker.py`, and the C++ programs in
`$MMDEPLOY_DIR/build/bin`.

Evaluate a converted model on a dataset with MMDeploy's `tools/test.py`:

```shell
python $MMDEPLOY_DIR/tools/test.py work_dirs/deploy/rtmpose-m/trt-fp16/deploy_cfg.py \
    configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_aic-coco-256x192.py \
    --model work_dirs/deploy/rtmpose-m/trt-fp16/end2end.engine --device cuda
```

and the same model through the SDK, with MMDeploy's SDK deploy config and
the folder of the converted model:

```shell
python $MMDEPLOY_DIR/tools/test.py $MMDEPLOY_DIR/configs/mmpose/pose-detection_sdk_static-256x192.py \
    configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_aic-coco-256x192.py \
    --model work_dirs/deploy/rtmpose-m/trt-fp16 --device cuda
```

The exported models do not do flip test, so compare their results with
PyTorch without it (`--cfg-options model.test_cfg.flip_test=False` for
`tools/test.py` of MMPose): with flip test, PyTorch gives RTMPose-m 77.8 and
HRNet-W32 77.1 AP on COCO val2017 (ground-truth boxes), without it 77.3 and
75.7, which is what ONNX Runtime and TensorRT give in FP32 and FP16
(MMDeploy's
[accuracy tables](https://github.com/yiluzhou/mmdeploy/blob/optimize-2026/docs/en/get_started.md#which-precision-to-use)).

### Compare speed and outputs with PyTorch

```shell
python tools/deployment/benchmark.py \
    configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_aic-coco-256x192.py \
    rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-256x192-63eb25f7_20230126.pth \
    --work-dir work_dirs/deploy/rtmpose-m --device cuda --sdk \
    --images data/coco/val2017 --num-images 50
```

runs PyTorch FP32, PyTorch with automatic mixed precision (FP16), and every
model converted into `--work-dir` (ONNX Runtime with the CUDA execution
provider on the GPU) on the same images, and prints a table such as:

| Model                 | Network ms (batch 1) | End-to-end ms/img | Keypoint distance to PyTorch FP32 (mean / max) | SDK ms/img | SDK vs PyTorch FP32 |
| --------------------- | -------------------- | ----------------- | ---------------------------------------------- | ---------- | ------------------- |
| PyTorch FP32          | 9.44                 | 18.77             | 0.000 / 0.00 px                                | -          | -                   |
| PyTorch AMP (FP16)    | 12.82                | 22.60             | 0.216 / 2.08 px                                | -          | -                   |
| ort-fp32              | 3.22                 | 15.31             | 0.036 / 2.08 px                                | 3.64       | 0.174 / 2.08 px     |
| ort-fp32 + CUDA graph | 1.42                 | 11.14             | 0.036 / 2.08 px                                | -          | -                   |
| ort-fp16              | 3.59                 | 14.06             | 0.260 / 2.08 px                                | 4.02       | 0.327 / 2.08 px     |
| ort-fp16 + CUDA graph | 3.69                 | 13.99             | 0.260 / 2.08 px                                | -          | -                   |
| trt-fp32              | 2.70                 | 13.44             | 0.024 / 2.08 px                                | 2.88       | 0.270 / 2.08 px     |
| trt-fp32 + CUDA graph | 2.08                 | 11.91             | 0.024 / 2.08 px                                | -          | -                   |
| trt-fp16              | 1.59                 | 11.77             | 0.705 / 2.95 px                                | 1.69       | 0.914 / 2.95 px     |
| trt-fp16 + CUDA graph | 0.72                 | 10.08             | 0.705 / 2.95 px                                | -          | -                   |

- **Network**: the network alone, from the preprocessed input on the device
  to the raw outputs (batch `--batch-size`, default 1). This is what the
  backends speed up.
- **End-to-end**: from a decoded image to the keypoints through the Python
  API (test pipeline, normalization, network, decoding), per image.
- **SDK** (`--sdk`): the same with the SDK, whose pre- and post-processing
  run in C++.
- **Keypoint distance**: mean and largest distance, in pixels of the image,
  between the keypoints of each model and those of PyTorch FP32, over the
  keypoints PyTorch scores at least 0.5, on all `--num-images` images. Each
  image is used as one person box, which is larger than a real box, so a
  pixel of the heatmap covers several pixels of the image.

With `--device cpu`, it compares PyTorch on the CPU with the ONNX Runtime
models on the CPU. `--out results.json` saves the numbers.
`--cuda-graph` also times the GPU backends with CUDA graphs
(`backend_config.cuda_graph=True`).

Measured with this script on an RTX 3090 and an i9-10850K (10 cores, AVX2),
batch 1, 50 COCO val2017 images; times in ms:

<!-- benchmark tables start -->

Network on the GPU, ms per image (ORT CUDA: ONNX Runtime with the CUDA execution provider):

| Model     | PyTorch FP32 | PyTorch AMP | ORT CUDA FP32 | TensorRT FP32 | TensorRT FP16 | TensorRT INT8 |
| --------- | ------------ | ----------- | ------------- | ------------- | ------------- | ------------- |
| RTMPose-m | 9.44         | 12.82       | 3.22          | 2.70          | 1.59          |               |
| HRNet-W32 | 44.28        | 57.98       | 16.47         | 5.39          | 4.13          | 5.53          |
| ViTPose-B | 7.85         | 11.13       | 5.70          | 2.32          | 1.20          |               |
| RTMO-s    | 12.71        | 18.39       | 9.93          | 3.54          | 2.71          |               |

Network on the CPU, ms per image:

| Model     | PyTorch FP32 | ORT FP32 | ORT FP16 | ORT INT8 static |
| --------- | ------------ | -------- | -------- | --------------- |
| RTMPose-m | 24.17        | 8.70     | 9.15     | 10.07           |
| HRNet-W32 | 79.13        | 31.34    | 31.52    | 22.04           |
| ViTPose-B | 99.84        | 84.65    | 89.20    |                 |
| RTMO-s    | 98.66        | 58.46    | 63.60    |                 |

End to end, ms per image (an empty cell: the SDK cannot run the model):

| Model     | PyTorch FP32 (GPU) | TensorRT FP16, Python API | TensorRT FP16, SDK | PyTorch FP32 (CPU) | ORT FP32 (CPU), Python API | ORT FP32 (CPU), SDK |
| --------- | ------------------ | ------------------------- | ------------------ | ------------------ | -------------------------- | ------------------- |
| RTMPose-m | 18.77              | 11.77                     | 1.69               | 31.69              | 21.81                      | 9.78                |
| HRNet-W32 | 52.73              | 13.75                     | 4.59               | 86.07              | 45.76                      | 32.02               |
| ViTPose-B | 17.55              | 12.02                     | 2.05               | 108.08             | 99.57                      | 83.87               |
| RTMO-s    | 31.42              | 14.92                     |                    | 114.50             | 71.94                      |                     |

Network on the GPU with CUDA graphs (`--cuda-graph`), ms per image:

| Model     | TensorRT FP16 | + CUDA graph | ORT CUDA FP32 | + CUDA graph |
| --------- | ------------- | ------------ | ------------- | ------------ |
| RTMPose-m | 1.59          | 0.72         | 3.22          | 1.42         |
| HRNet-W32 | 4.13          | 2.01         | 16.47         | 5.12         |
| ViTPose-B | 1.20          | 0.97         | 5.70          | 2.79         |
| RTMO-s    | 2.71          | 1.48         | 9.93          | 8.53         |

<!-- benchmark tables end -->

What the numbers show:

- **On the GPU, TensorRT FP16 runs the networks 5 to 11 times faster than
  PyTorch FP32.** At batch 1, PyTorch spends most of its time launching GPU
  kernels from Python, not computing; this is also why automatic mixed
  precision (AMP) is slower than FP32 here. ONNX Runtime with the CUDA
  execution provider is 1.3 to 3 times faster than PyTorch.
- **CUDA graphs halve the GPU time of TensorRT FP16 for most models**
  (RTMPose-m 0.72 instead of 1.59 ms, HRNet-W32 2.01 instead of 4.13 ms)
  and make ONNX Runtime with CUDA 1.2 to 3.2 times faster, with the same
  outputs. They help less for ViTPose-B, and ONNX Runtime with RTMO, whose
  NMS runs on the CPU.
- **End to end, the SDK is much faster than the Python API.** Through the
  Python API, preparing the image and decoding the keypoints in Python take
  about 10 ms per image, more than the network itself; the SDK does them in
  C++. With TensorRT FP16, RTMPose-m takes 1.7 ms per image with the SDK,
  11.8 ms with the Python API and 18.8 ms with PyTorch.
- **On the CPU, ONNX Runtime FP32 is 2.5 to 2.8 times faster than PyTorch**
  for the convolutional models (RTMPose-m, HRNet-W32) and 1.7 times for RTMO-s, but
  only 1.2 times for ViTPose-B. FP16 is not faster on the CPU (most x86
  CPUs have no FP16 arithmetic); it only halves the model file.
- **INT8 suits HRNet, not RTMPose.** Static INT8 makes HRNet-W32 1.4 times
  faster on the CPU than FP32 (COCO AP 75.3 instead of 75.8, from MMDeploy's
  tables); for RTMPose-m it is not faster and moves the keypoints by tens of
  pixels (AP 72.3 instead of 77.3). TensorRT INT8 is slower than TensorRT
  FP16 for HRNet-W32 on this GPU.
- **FP32 backends give the keypoints of PyTorch** (at most 0.15 px apart on
  average), FP16 0.03 to 0.7 px apart (2.7 px for RTMO-s with TensorRT
  FP16); in MMDeploy's tables, FP16 costs at most 0.1 AP.
- **The SDK gives the keypoints of the Python API.** Its C++ pre- and
  post-processing follows MMPose 1.x: the same box, the same affine warp
  (also UDP, as ViTPose uses) and the same decoding. On COCO val2017 with
  ground-truth boxes (TensorRT FP16, MMDeploy's `tools/test.py`), the SDK and
  the Python API give the same AP: RTMPose-m 77.3, HRNet-W32 75.8, ViTPose-B
  77.4. On the images above, the SDK's keypoints are on average at most
  0.3 px further from those of PyTorch FP32 than the Python API's with the
  same backend model (4 px with MMDeploy builds older than 4 December
  2026). A single keypoint can still move by one heatmap pixel where a
  heatmap has two almost equal peaks, because the SDK's OpenCV and the
  OpenCV of Python warp the image very slightly differently. The SDK does
  not run RTMO and YOLOX-Pose (`BottomupResize` and their decoding are not
  implemented in C++): loading them raises an error. Use the Python API for
  them.
- **RTMO keeps the people PyTorch keeps** because `convert.py` sets the NMS
  thresholds of the exported model to those of the model config (IoU 0.65,
  score 0.1); MMDeploy's RTMO deploy configs use 0.5 and 0.05, with which
  the exported model dropped overlapping people that PyTorch keeps in 1 to
  2 of these 50 images.

### Which backend to use

| Your situation                                         | Use                                                                                             |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| NVIDIA GPU, lowest latency                             | TensorRT FP16 (`trt-fp16`) with the SDK (C++ or Python); for RTMO, with the Python API          |
| NVIDIA GPU, Python API, batch 1                        | `trt-fp16` with `backend_config = dict(cuda_graph=True)`                                        |
| Keypoints must match PyTorch                           | `ort-fp32` or `trt-fp32` with the Python API                                                    |
| CPU                                                    | `ort-fp32` with the SDK; for HRNet-like models, `ort-int8` after checking accuracy on your data |
| RTMPose, RTMO and other CSPNeXt models on the CPU      | `ort-fp32`, not INT8                                                                            |
| Smaller model files                                    | `ort-fp16` (half the size, the accuracy of FP32)                                                |
| Flip test, or post-processing the export does not have | PyTorch (`mmpose.apis`)                                                                         |

Convert TensorRT engines on the machine that runs them, and check the
accuracy of the converted model on your validation data with MMDeploy's
`tools/test.py` before you deploy it.

## Deployment with MMDeploy

This and the following sections describe MMDeploy 1.x on the older stack
(Python 3.8 to 3.11, PyTorch 1.x and 2.0). On the `optimize-2026` branch, see
[Deploy with MMDeploy (optimize-2026 branch)](#deploy-with-mmdeploy-optimize-2026-branch).

### Introduction to MMDeploy

MMDeploy is the OpenMMLab model deployment toolbox, providing a unified deployment experience for various algorithm libraries. With MMDeploy, developers can easily generate SDKs tailored to specific hardware from MMPose, saving a lot of adaptation time.

- You can directly download SDK versions of models (ONNX, TensorRT, ncnn, etc.) from the [ OpenMMLab Deploee](https://platform.openmmlab.com/deploee).
- We also support [Online Model Conversion](https://platform.openmmlab.com/deploee/task-convert-list), so you don't need to install MMDeploy locally.

For more information and usage guidelines, see the [MMDeploy documentation](https://mmdeploy.readthedocs.io/en/latest/get_started.html).

### Supported Models

| Model                                                                                                     | Task          | ONNX Runtime | TensorRT | ncnn | PPLNN | OpenVINO | CoreML | TorchScript |
| :-------------------------------------------------------------------------------------------------------- | :------------ | :----------: | :------: | :--: | :---: | :------: | :----: | :---------: |
| [HRNet](https://mmpose.readthedocs.io/en/latest/model_zoo_papers/backbones.html#hrnet-cvpr-2019)          | PoseDetection |      Y       |    Y     |  Y   |   N   |    Y     |   Y    |      Y      |
| [MSPN](https://mmpose.readthedocs.io/en/latest/model_zoo_papers/backbones.html#mspn-arxiv-2019)           | PoseDetection |      Y       |    Y     |  Y   |   N   |    Y     |   Y    |      Y      |
| [LiteHRNet](https://mmpose.readthedocs.io/en/latest/model_zoo_papers/backbones.html#litehrnet-cvpr-2021)  | PoseDetection |      Y       |    Y     |  Y   |   N   |    Y     |   Y    |      Y      |
| [Hourglass](https://mmpose.readthedocs.io/en/latest/model_zoo_papers/algorithms.html#hourglass-eccv-2016) | PoseDetection |      Y       |    Y     |  Y   |   N   |    Y     |   Y    |      Y      |
| [SimCC](https://mmpose.readthedocs.io/en/latest/model_zoo_papers/algorithms.html#simcc-eccv-2022)         | PoseDetection |      Y       |    Y     |  Y   |   N   |    Y     |   Y    |      Y      |
| [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)                                | PoseDetection |      Y       |    Y     |  Y   |   N   |    Y     |   Y    |      Y      |
| [YoloX-Pose](https://github.com/open-mmlab/mmpose/tree/main/projects/yolox_pose)                          | PoseDetection |      Y       |    Y     |  N   |   N   |    Y     |   Y    |      Y      |

### Installation

Before starting the deployment, you need to make sure that MMPose, MMDetection, and MMDeploy are correctly installed. Please follow the installation instructions below:

- [Installation of MMPose and MMDetection](../installation.md)
- [Installation of MMDeploy](https://mmdeploy.readthedocs.io/en/latest/04-supported-codebases/mmpose.html)

Depending on the backend you choose for deployment, some backends require **compilation of custom operators** supported by MMDeploy. Please refer to the corresponding documentation to ensure that the environment is set up correctly:

- [ONNX](https://mmdeploy.readthedocs.io/en/latest/05-supported-backends/onnxruntime.html)
- [TensorRT](https://mmdeploy.readthedocs.io/en/latest/05-supported-backends/tensorrt.html)
- [OpenVINO](https://mmdeploy.readthedocs.io/en/latest/05-supported-backends/openvino.html)
- [ncnn](https://mmdeploy.readthedocs.io/en/latest/05-supported-backends/ncnn.html)
- [TorchScript](https://mmdeploy.readthedocs.io/en/latest/05-supported-backends/torchscript.html)
- [More](https://github.com/open-mmlab/mmdeploy/tree/main/docs/en/05-supported-backends)

### Model Conversion

After completing the installation, you can start model deployment. You can use the provided [tools/deploy.py](https://github.com/open-mmlab/mmdeploy/blob/main/tools/deploy.py) script in MMDeploy to easily convert MMPose models to different deployment backends.

Here's how you can use it:

```shell
python ./tools/deploy.py \
    ${DEPLOY_CFG_PATH} \
    ${MODEL_CFG_PATH} \
    ${MODEL_CHECKPOINT_PATH} \
    ${INPUT_IMG} \
    --test-img ${TEST_IMG} \
    --work-dir ${WORK_DIR} \
    --calib-dataset-cfg ${CALIB_DATA_CFG} \
    --device ${DEVICE} \
    --log-level INFO \
    --show \
    --dump-info
```

Parameter descriptions:

- `deploy_cfg`: Deployment configuration specific to mmdeploy, including inference framework type, quantization, and whether the input shape is dynamic or static. The configuration files may have reference relationships, and `configs/mmpose/pose-detection_simcc_onnxruntime_dynamic.py` is an example.

- `model_cfg`: Model configuration specific to the mm algorithm library, e.g., `mmpose/configs/body_2d_keypoint/rtmpose/coco/rtmpose-m_8xb256-420e_aic-coco-256x192.py`, independent of mmdeploy path.

- `checkpoint`: Path to the torch model. It can be a local file path or a download link (e.g., `http/https`).

- `img`: Path to the test image or point cloud file used for model conversion.

- `--test-img`: Path to the image file used to test the model. Default is set to `None`.

- `--work-dir`: Working directory to save logs and model files.

- `--calib-dataset-cfg`: This parameter only takes effect in `int8` mode and is used for the calibration dataset configuration file. If not provided in `int8` mode, the script will automatically use the 'val' dataset from the model configuration file for calibration.

- `--device`: Device used for model conversion. Default is `cpu`, but for trt, you can use `cuda:0`, for example.

- `--log-level`: Set the log level, with options including 'CRITICAL', 'FATAL', 'ERROR', 'WARN', 'WARNING', 'INFO', 'DEBUG', and 'NOTSET'. Default is `INFO`.

- `--show`: Whether to display the detection results.

- `--dump-info`: Whether to output SDK information.

#### How to Find the Deployment Configuration File for an MMPose Model

1. All deployment configuration files related to MMPose are stored in the [configs/mmpose/](https://github.com/open-mmlab/mmdeploy/tree/main/configs/mmpose) directory.
2. The naming convention for deployment configuration files is `{Task}_{Algorithm}_{Backend}_{Dynamic/Static}_{Input Size}`.

#### RTMPose Model Export Example

In this section, we demonstrate how to export the RTMPose model in ONNX and TensorRT formats. For more information, refer to the [MMDeploy documentation](https://mmdeploy.readthedocs.io/en/latest/02-how-to-run/convert_model.html).

- ONNX Configuration

  - [pose-detection_simcc_onnxruntime_dynamic.py](https://github.com/open-mmlab/mmdeploy/blob/main/configs/mmpose/pose-detection_simcc_onnxruntime_dynamic.py)

- TensorRT Configuration

  - [pose-detection_simcc_tensorrt_dynamic-256x192.py](https://github.com/open-mmlab/mmdeploy/blob/main/configs/mmpose/pose-detection_simcc_tensorrt_dynamic-256x192.py)

- More

  |  Backend  | Config                                                                                                                                                               |
  | :-------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | ncnn-fp16 | [pose-detection_simcc_ncnn-fp16_static-256x192.py](https://github.com/open-mmlab/mmdeploy/blob/main/configs/mmpose/pose-detection_simcc_ncnn-fp16_static-256x192.py) |
  |  CoreML   | [pose-detection_simcc_coreml_static-256x192.py](https://github.com/open-mmlab/mmdeploy/blob/main/configs/mmpose/pose-detection_simcc_coreml_static-256x192.py)       |
  | OpenVINO  | [pose-detection_simcc_openvino_static-256x192.py](https://github.com/open-mmlab/mmdeploy/blob/main/configs/mmpose/pose-detection_simcc_openvino_static-256x192.py)   |
  |   RKNN    | [pose-detection_simcc_rknn-fp16_static-256x192.py](https://github.com/open-mmlab/mmdeploy/blob/main/configs/mmpose/pose-detection_simcc_rknn-fp16_static-256x192.py) |

If you need to modify the deployment configuration, please refer to the [MMDeploy config tutorial](https://mmdeploy.readthedocs.io/en/latest/02-how-to-run/write_config.html).

The file structure used in this tutorial is as follows:

```shell
|----mmdeploy
|----mmpose
```

##### ONNX

Run the following command:

```shell
# Go to the mmdeploy directory
cd ${PATH_TO_MMDEPLOY}

# Convert RTMPose
# The input model path can be a local path or a download link.
python tools/deploy.py \
    configs/mmpose/pose-detection_simcc_onnxruntime_dynamic.py \
    ../mmpose/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py \
    https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-256x192-63eb25f7_20230126.pth \
    demo/resources/human-pose.jpg \
    --work-dir rtmpose-ort/rtmpose-m \
    --device cpu \
    --show \
    --dump-info   # Export SDK info
```

The default exported model file is `{work-dir}/end2end.onnx`

##### TensorRT

Run the following command:

```shell
# Go to the mmdeploy directory
cd ${PATH_TO_MMDEPLOY}

# Convert RTMPose
# The input model path can be a local path or a download link.
python tools/deploy.py \
    configs/mmpose/pose-detection_simcc_tensorrt_dynamic-256x192.py \
    ../mmpose/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py \
    https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-256x192-63eb25f7_20230126.pth \
    demo/resources/human-pose.jpg \
    --work-dir rtmpose-trt/rtmpose-m \
    --device cuda:0 \
    --show \
    --dump-info   # Export SDK info
```

The default exported model file is `{work-dir}/end2end.engine`

If the model is successfully exported, you will see the detection results on the sample image:

![convert_models](https://user-images.githubusercontent.com/13503330/217726963-7815dd01-561a-4605-b0c6-07b6fe1956c3.png)

###### Advanced Settings

If you want to use TensorRT-FP16, you can enable it by modifying the following MMDeploy configuration:

```Python
# in MMDeploy config
backend_config = dict(
    type='tensorrt',
    common_config=dict(
        fp16_mode=True  # Enable FP16
    ))
```

### Model Profiling

If you want to test the inference speed of the model in the deployment framework, MMDeploy provides a convenient script called `tools/profiler.py`.

You need to prepare a folder containing test images named `./test_images`, and the profiler will randomly extract images from this directory for model profiling.

```shell
# Go to the mmdeploy directory
cd ${PATH_TO_MMDEPLOY}

python tools/profiler.py \
    configs/mmpose/pose-detection_simcc_onnxruntime_dynamic.py \
    ../mmpose/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py \
    ../test_images \
    --model {WORK_DIR}/end2end.onnx \
    --shape 256x192 \
    --device cpu \
    --warmup 50 \
    --num-iter 200
```

The profiling results will be displayed as follows:

```shell
01/30 15:06:35 - mmengine - INFO - [onnxruntime]-70 times per count: 8.73 ms, 114.50 FPS
01/30 15:06:36 - mmengine - INFO - [onnxruntime]-90 times per count: 9.05 ms, 110.48 FPS
01/30 15:06:37 - mmengine - INFO - [onnxruntime]-110 times per count: 9.87 ms, 101.32 FPS
01/30 15:06:37 - mmengine - INFO - [onnxruntime]-130 times per count: 9.99 ms, 100.10 FPS
01/30 15:06:38 - mmengine - INFO - [onnxruntime]-150 times per count: 10.39 ms, 96.29 FPS
01/30 15:06:39 - mmengine - INFO - [onnxruntime]-170 times per count: 10.77 ms, 92.86 FPS
01/30 15:06:40 - mmengine - INFO - [onnxruntime]-190 times per count: 10.98 ms, 91.05 FPS
01/30 15:06:40 - mmengine - INFO - [onnxruntime]-210 times per count: 11.19 ms, 89.33 FPS
01/30 15:06:41 - mmengine - INFO - [onnxruntime]-230 times per count: 11.16 ms, 89.58 FPS
01/30 15:06:42 - mmengine - INFO - [onnxruntime]-250 times per count: 11.06 ms, 90.41 FPS
----- Settings:
+------------+---------+
| batch size |    1    |
|   shape    | 256x192 |
| iterations |   200   |
|   warmup   |    50   |
+------------+---------+
----- Results:
+--------+------------+---------+
| Stats  | Latency/ms |   FPS   |
+--------+------------+---------+
|  Mean  |   11.060   |  90.412 |
| Median |   11.852   |  84.375 |
|  Min   |   7.812    | 128.007 |
|  Max   |   13.690   |  73.044 |
+--------+------------+---------+
```

```{note}
If you want to learn more about profiler and its more parameter settings and functionality, you can refer to the [Profiler documentation](https://mmdeploy.readthedocs.io/en/main/02-how-to-run/useful_tools.html#profiler).
```

### Model Accuracy Testing

If you want to test the inference accuracy of the model in the deployment framework, MMDeploy provides a convenient script called `tools/test.py`.

```shell
# Go to the mmdeploy directory
cd ${PATH_TO_MMDEPLOY}

python tools/test.py \
    configs/mmpose/pose-detection_simcc_onnxruntime_dynamic.py \
    ./mmpose/projects/rtmpose/rtmpose/body_2d_keypoint/rtmpose-m_8xb256-420e_coco-256x192.py \
    --model {PATH_TO_MODEL}/rtmpose_m.pth \
    --device cpu
```

```{note}
For more detailed content, please refer to the [MMDeploy documentation](https://github.com/open-mmlab/mmdeploy/blob/main/docs/en/02-how-to-run/profile_model.md).
```

With this, you have covered the steps for model simplification and deployment using MMDeploy for MMPose models. It includes converting models to different formats (ONNX, TensorRT, etc.), testing inference speed, and accuracy in the deployment framework.
