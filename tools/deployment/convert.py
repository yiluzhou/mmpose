# Copyright (c) OpenMMLab. All rights reserved.
"""Convert an MMPose model to ONNX Runtime and TensorRT with MMDeploy.

    python tools/deployment/convert.py CONFIG CHECKPOINT \
        --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/rtmpose-m

For each target, picks MMDeploy's deploy config for the kind of model
(heatmap, SimCC, RTMO or YOLOX-Pose; also MMDetection detectors, such as the
person detectors that top-down models need), sets the input size (and, for
one-stage models, the NMS thresholds) of the model config, saves it as
``<work-dir>/<target>/deploy_cfg.py`` and runs MMDeploy's ``tools/deploy.py``,
which writes the backend model (``end2end.onnx`` or ``end2end.engine``) and
the files of the MMDeploy SDK into the same folder.
``tools/deployment/benchmark.py`` then compares the speed and the outputs of
the converted models with the PyTorch model.

Targets:

==========  =====================================================  ========
Target      Backend model                                          Device
==========  =====================================================  ========
ort-fp32    ONNX Runtime, FP32 (runs on the CPU and the CUDA EP)    any
ort-fp16    ONNX Runtime, FP16 weights and compute                 any
ort-int8    ONNX Runtime, static INT8 (calibrated)                 any
trt-fp32    TensorRT engine, FP32                                   GPU
trt-fp16    TensorRT engine, FP16                                   GPU
trt-int8    TensorRT engine, INT8 (heatmap models only)             GPU
==========  =====================================================  ========

INT8 targets calibrate on images of the model config's validation dataset
(``--calib-dataset-cfg`` to use another one). TensorRT engines run only on
the GPU model and TensorRT version that built them.
"""
import argparse
import os
import os.path as osp
import subprocess
import sys
import time

from mmengine.config import Config

# MMDeploy deploy configs (in MMDeploy's configs/mmpose, or configs/mmdet for
# detectors) for each kind of model and target. None: no deploy config for
# this pair.
DEPLOY_CFGS = {
    'detection': {
        'ort-fp32':
        'detection/detection_onnxruntime_dynamic.py',
        'ort-fp16':
        'detection/detection_onnxruntime-fp16_dynamic.py',
        'ort-int8':
        'detection/detection_onnxruntime-int8_dynamic.py',
        'trt-fp32':
        'detection/detection_tensorrt_dynamic-320x320-1344x1344.py',
        'trt-fp16':
        'detection/detection_tensorrt-fp16_dynamic-320x320-1344x1344.py',
        'trt-int8':
        'detection/detection_tensorrt-int8_dynamic-320x320-1344x1344.py',
    },
    'heatmap': {
        'ort-fp32': 'pose-detection_onnxruntime_static.py',
        'ort-fp16': 'pose-detection_onnxruntime-fp16_static.py',
        'ort-int8': 'pose-detection_onnxruntime-int8_static.py',
        'trt-fp32': 'pose-detection_tensorrt_static-256x192.py',
        'trt-fp16': 'pose-detection_tensorrt-fp16_static-256x192.py',
        'trt-int8': 'pose-detection_tensorrt-int8_static-256x192.py',
    },
    'simcc': {
        'ort-fp32': 'pose-detection_simcc_onnxruntime_dynamic.py',
        'ort-fp16': 'pose-detection_simcc_onnxruntime-fp16_dynamic.py',
        'ort-int8': 'pose-detection_simcc_onnxruntime-int8_dynamic.py',
        'trt-fp32': 'pose-detection_simcc_tensorrt_dynamic-256x192.py',
        'trt-fp16': 'pose-detection_simcc_tensorrt-fp16_dynamic-256x192.py',
        'trt-int8': None,
    },
    'rtmo': {
        'ort-fp32':
        'pose-detection_rtmo_onnxruntime_dynamic.py',
        'ort-fp16':
        'pose-detection_rtmo_onnxruntime-fp16_dynamic.py',
        'ort-int8':
        'pose-detection_rtmo_onnxruntime-int8_dynamic.py',
        # the FP16 config with FP16 turned off
        'trt-fp32':
        ('pose-detection_rtmo_tensorrt-fp16_dynamic-640x640.py',
         dict(backend_config=dict(common_config=dict(fp16_mode=False)))),
        'trt-fp16':
        'pose-detection_rtmo_tensorrt-fp16_dynamic-640x640.py',
        'trt-int8':
        None,
    },
    'yolox-pose': {
        'ort-fp32':
        'pose-detection_yolox-pose_onnxruntime_dynamic.py',
        'ort-fp16':
        None,
        'ort-int8':
        None,
        'trt-fp32':
        'pose-detection_yolox-pose_tensorrt_dynamic-640x640.py',
        'trt-fp16':
        ('pose-detection_yolox-pose_tensorrt_dynamic-640x640.py',
         dict(backend_config=dict(common_config=dict(fp16_mode=True)))),
        'trt-int8':
        None,
    },
}
TARGETS = list(DEPLOY_CFGS['heatmap'])
HEATMAP_CODECS = ('MSRAHeatmap', 'UDPHeatmap', 'MegviiHeatmap',
                  'RegressionLabel', 'IntegralRegressionLabel')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert an MMPose model with MMDeploy')
    parser.add_argument('config', help='model config file')
    parser.add_argument('checkpoint', help='checkpoint file or URL')
    parser.add_argument(
        '--targets',
        nargs='+',
        default=['ort-fp32'],
        choices=TARGETS,
        help='backends and precisions to convert to')
    parser.add_argument(
        '--work-dir',
        required=True,
        help='output folder; each target gets a subfolder')
    parser.add_argument(
        '--mmdeploy',
        default=os.environ.get('MMDEPLOY_DIR'),
        help='MMDeploy source folder (with tools/ and configs/). Defaults '
        'to $MMDEPLOY_DIR, or the folder of the installed mmdeploy package')
    parser.add_argument(
        '--img',
        default=osp.join(
            osp.dirname(__file__), '../../tests/data/coco/000000000785.jpg'),
        help='image for the export and the check of tools/deploy.py')
    parser.add_argument(
        '--device',
        default='cuda',
        help='device for the conversion (TensorRT needs cuda)')
    parser.add_argument(
        '--calib-dataset-cfg',
        help='config whose val_dataloader gives the INT8 calibration '
        'images (default: the model config\'s)')
    parser.add_argument(
        '--deploy-cfg',
        help='use this deploy config instead of picking one (one target)')
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='skip targets whose backend model exists already')
    return parser.parse_args()


def find_mmdeploy(path):
    if path is None:
        try:
            import mmdeploy
        except ImportError:
            sys.exit('mmdeploy is not installed; install it (see '
                     'docs/en/user_guides/how_to_deploy.md) or pass '
                     '--mmdeploy')
        path = osp.dirname(osp.dirname(osp.abspath(mmdeploy.__file__)))
    if not osp.isfile(osp.join(path, 'tools', 'deploy.py')):
        sys.exit(f'{path} is not an MMDeploy source folder (no '
                 'tools/deploy.py); pass --mmdeploy /path/to/mmdeploy')
    return osp.abspath(path)


def model_kind(cfg):
    if 'codec' not in cfg and cfg.model.type not in ('TopdownPoseEstimator',
                                                     'BottomupPoseEstimator'):
        return 'detection'  # an MMDetection detector
    codec = cfg.get('codec')
    if isinstance(codec, (list, tuple)):
        codec = codec[-1]
    codec_type = codec['type'] if codec else None
    if cfg.model.type == 'BottomupPoseEstimator':
        if codec_type == 'YOLOXPoseAnnotationProcessor':
            if cfg.model.head.type == 'RTMOHead':
                return 'rtmo'
            return 'yolox-pose'
        sys.exit(f'MMDeploy does not support bottom-up models with '
                 f'{codec_type}; it supports RTMO and YOLOX-Pose')
    if cfg.model.type != 'TopdownPoseEstimator':
        sys.exit(f'MMDeploy does not support {cfg.model.type}')
    if codec_type == 'SimCCLabel':
        return 'simcc'
    if codec_type in HEATMAP_CODECS:
        return 'heatmap'
    sys.exit(f'No deploy config for models with the {codec_type} codec')


def input_size(cfg):
    """(width, height) of the network input (None: any size)."""
    if 'codec' not in cfg:
        return None
    codec = cfg.get('codec')
    if isinstance(codec, (list, tuple)):
        codec = codec[-1]
    return tuple(codec['input_size'])


def set_input_size(deploy_cfg, kind, size):
    """Make the input shapes of a deploy config match the model."""
    if size is None:
        return
    w, h = size
    if kind in ('heatmap', 'simcc'):
        deploy_cfg.onnx_config.input_shape = [w, h]
    for item in deploy_cfg.backend_config.get('model_inputs', []):
        for shapes in item.get('input_shapes', {}).values():
            for key in ('min_shape', 'opt_shape', 'max_shape'):
                if key in shapes:
                    shapes[key] = list(shapes[key][:-2]) + [h, w]


def match_postprocessing(deploy_cfg, model_cfg):
    """Use the NMS settings of the model config in the exported model.

    MMDeploy's RTMO and YOLOX-Pose configs have fixed thresholds (IoU 0.5,
    score 0.05), which differ from the model configs (RTMO: IoU 0.65, score
    0.1) and so keep fewer overlapping people than PyTorch does.
    """
    test_cfg = model_cfg.model.get('test_cfg', {})
    post = deploy_cfg.codebase_config.get('post_processing')
    if post is None:
        return
    if 'nms_thr' in test_cfg:
        post['iou_threshold'] = test_cfg['nms_thr']
    if 'score_thr' in test_cfg:
        post['score_threshold'] = test_cfg['score_thr']


def build_deploy_cfg(mmdeploy_dir, kind, target, model_cfg, out_path):
    entry = DEPLOY_CFGS[kind][target]
    if entry is None:
        return None
    name, extra = (entry, None) if isinstance(entry, str) else entry
    codebase = 'mmdet' if kind == 'detection' else 'mmpose'
    base = osp.join(mmdeploy_dir, 'configs', codebase, name)
    deploy_cfg = Config.fromfile(base)
    if extra:
        deploy_cfg.merge_from_dict(extra)
    set_input_size(deploy_cfg, kind, input_size(model_cfg))
    if kind in ('rtmo', 'yolox-pose'):
        match_postprocessing(deploy_cfg, model_cfg)
    deploy_cfg.dump(out_path)
    return base


def main():
    args = parse_args()
    mmdeploy_dir = find_mmdeploy(args.mmdeploy)
    model_cfg = Config.fromfile(args.config)
    kind = model_kind(model_cfg)
    if args.deploy_cfg and len(args.targets) != 1:
        sys.exit('--deploy-cfg needs exactly one target')
    print(f'Model kind: {kind}, input size (w, h): {input_size(model_cfg)}, '
          f'MMDeploy: {mmdeploy_dir}')

    failed = []
    for target in args.targets:
        out = osp.abspath(osp.join(args.work_dir, target))
        os.makedirs(out, exist_ok=True)
        deploy_cfg = osp.join(out, 'deploy_cfg.py')
        if args.deploy_cfg:
            Config.fromfile(args.deploy_cfg).dump(deploy_cfg)
            base = args.deploy_cfg
        else:
            base = build_deploy_cfg(mmdeploy_dir, kind, target, model_cfg,
                                    deploy_cfg)
            if base is None:
                print(f'[{target}] skipped: MMDeploy has no deploy config '
                      f'for {kind} models and this target')
                continue
        model_file = 'end2end.engine' if target.startswith('trt') \
            else 'end2end.onnx'
        if args.skip_existing and osp.exists(osp.join(out, model_file)):
            print(f'[{target}] exists: {out}')
            continue
        device = 'cuda' if target.startswith('trt') else args.device
        cmd = [
            sys.executable,
            osp.join(mmdeploy_dir, 'tools',
                     'deploy.py'), deploy_cfg, args.config, args.checkpoint,
            args.img, '--work-dir', out, '--device', device, '--dump-info'
        ]
        if args.calib_dataset_cfg and 'int8' in target:
            cmd += ['--calib-dataset-cfg', args.calib_dataset_cfg]
        print(f'[{target}] {osp.basename(base)} -> {out}', flush=True)
        t0 = time.time()
        with open(osp.join(out, 'convert.log'), 'w') as log:
            ret = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        ok = ret.returncode == 0 and osp.exists(osp.join(out, model_file))
        print(f'[{target}] {"done" if ok else "FAILED"} in '
              f'{time.time() - t0:.0f} s (log: {out}/convert.log)')
        if not ok:
            failed.append(target)
    if failed:
        sys.exit(f'Failed: {" ".join(failed)}')


if __name__ == '__main__':
    main()
