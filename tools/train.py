# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import os.path as osp
import sys

from mmengine.config import Config, DictAction
from mmengine.runner import Runner

from mmpose.utils import raise_num_workers
from mmpose.utils.checkpoint import checkpoint_backbone
from mmpose.utils.compile import compile_model


def use_expandable_segments():
    """Let PyTorch's CUDA allocator grow and shrink its memory segments.

    By default the allocator keeps blocks cut from fixed segments, which
    fragments memory when input sizes change from batch to batch (bottom-up and
    one-stage models with random resizing): RTMO-s reserved 34 GB for 23 GB of
    tensors. Expandable segments keep the reserved memory close to what is
    allocated. Values in ``PYTORCH_CUDA_ALLOC_CONF`` or ``PYTORCH_ALLOC_CONF``
    take precedence. The setting is read when CUDA memory is first allocated,
    so this must run before that. Expandable segments are only available on
    Linux. On WSL2 a job that needs more memory than the GPU has then fails
    with an out-of-memory error instead of spilling slowly into system
    memory; ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`` restores
    the default allocator.
    """
    names = ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF',
             'PYTORCH_HIP_ALLOC_CONF')
    if sys.platform.startswith('linux') and not any(n in os.environ
                                                    for n in names):
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def use_fused_optimizer(cfg):
    """Run Adam and AdamW as one fused CUDA kernel per step with ``--amp``.

    Most of MMPose's training configs use Adam or AdamW. PyTorch's fused
    implementation does the same update in fewer kernels and takes the loss
    scale directly, so the optimizer step no longer waits for the GPU to
    check for infinite gradients. It rounds differently in the last bits,
    so it is used only with ``--amp``, which changes the arithmetic anyway;
    in float32 it is hardly faster. Left alone when the config chooses an
    implementation (``fused`` or ``foreach``) or uses another optimizer,
    and with ``--exact``.

    Returns:
        bool: Whether the config was changed.
    """
    import torch
    optimizer = cfg.get('optim_wrapper', {}).get('optimizer')
    if not optimizer or not torch.cuda.is_available():
        return False
    kind = optimizer.get('type')
    if kind in (torch.optim.Adam, torch.optim.AdamW):
        kind = kind.__name__
    if kind not in ('Adam', 'AdamW', 'torch.Adam', 'torch.AdamW'):
        return False
    if 'fused' in optimizer or 'foreach' in optimizer:
        return False
    optimizer.fused = True
    return True


def parse_args():
    parser = argparse.ArgumentParser(description='Train a pose model')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--resume',
        nargs='?',
        type=str,
        const='auto',
        help='If specify checkpint path, resume from it, while if not '
        'specify, try to auto resume from the latest checkpoint '
        'in the work directory.')
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--amp-dtype',
        choices=['float16', 'bfloat16'],
        help='data type of the mixed-precision training enabled by --amp '
        '(default: float16). bfloat16 needs an Ampere (RTX 30 series, A100) '
        'or newer GPU.')
    parser.add_argument(
        '--channels-last',
        action='store_true',
        help='feed the model channels-last (NHWC) images, which makes '
        'convolutions faster on tensor cores, especially with --amp')
    parser.add_argument(
        '--tf32',
        action='store_true',
        help='compute float32 matrix products (linear layers, attention) '
        'in TF32 on Ampere or newer GPUs: faster for transformer models, '
        'with a 10-bit mantissa for the inputs. Convolutions already use '
        'TF32 by default in PyTorch')
    parser.add_argument(
        '--grad-checkpoint',
        action='store_true',
        help='keep less in GPU memory: recompute the activations of the '
        'backbone blocks in the backward pass. Same results, slower steps')
    parser.add_argument(
        '--compile',
        nargs='?',
        const='default',
        choices=['default', 'reduce-overhead', 'max-autotune'],
        help='compile the backbone, neck and head with torch.compile, '
        'optionally with a mode. Faster for most CNNs after a compilation '
        'time of up to a few minutes; slower for some models such as '
        'RTMPose and RTMO. Not with --grad-checkpoint')
    parser.add_argument(
        '--exact',
        action='store_true',
        help='keep everything that changes results, even in the last bits or '
        'within random variation, as in the config: the number of data '
        'loader workers is not raised, and with --amp Adam and AdamW are '
        'not fused')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    parser.add_argument(
        '--auto-scale-lr',
        action='store_true',
        help='whether to auto scale the learning rate according to the '
        'actual batch size and the original batch size.')
    parser.add_argument(
        '--show-dir',
        help='directory where the visualization images will be saved.')
    parser.add_argument(
        '--show',
        action='store_true',
        help='whether to display the prediction results in a window.')
    parser.add_argument(
        '--interval',
        type=int,
        default=1,
        help='visualize per interval samples.')
    parser.add_argument(
        '--wait-time',
        type=float,
        default=1,
        help='display time of every window. (second)')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/train.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if args.compile and args.grad_checkpoint:
        parser.error('--compile and --grad-checkpoint cannot be combined')
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def merge_args(cfg, args):
    """Merge CLI arguments to config."""
    if args.no_validate:
        cfg.val_cfg = None
        cfg.val_dataloader = None
        cfg.val_evaluator = None

    cfg.launcher = args.launcher

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    # enable automatic-mixed-precision training
    if args.amp is True:
        from mmengine.optim import AmpOptimWrapper, OptimWrapper
        optim_wrapper = cfg.optim_wrapper.get('type', OptimWrapper)
        assert optim_wrapper in (OptimWrapper, AmpOptimWrapper,
                                 'OptimWrapper', 'AmpOptimWrapper'), \
            '`--amp` is not supported custom optimizer wrapper type ' \
            f'`{optim_wrapper}.'
        cfg.optim_wrapper.type = 'AmpOptimWrapper'
        cfg.optim_wrapper.setdefault('loss_scale', 'dynamic')
        if args.amp_dtype is not None:
            cfg.optim_wrapper.dtype = args.amp_dtype
    elif args.amp_dtype is not None:
        raise ValueError('`--amp-dtype` needs `--amp`.')

    if args.channels_last:
        preprocessor = cfg.model.get('data_preprocessor', None)
        assert preprocessor is not None and preprocessor.get(
            'type', 'PoseDataPreprocessor') == 'PoseDataPreprocessor', \
            '`--channels-last` needs `PoseDataPreprocessor` as the ' \
            'data preprocessor of the model.'
        preprocessor.channels_last = True

    # resume training
    if args.resume == 'auto':
        cfg.resume = True
        cfg.load_from = None
    elif args.resume is not None:
        cfg.resume = True
        cfg.load_from = args.resume

    # enable auto scale learning rate
    if args.auto_scale_lr:
        cfg.auto_scale_lr.enable = True

    # visualization
    if args.show or (args.show_dir is not None):
        assert 'visualization' in cfg.default_hooks, \
            'PoseVisualizationHook is not set in the ' \
            '`default_hooks` field of config. Please set ' \
            '`visualization=dict(type="PoseVisualizationHook")`'

        cfg.default_hooks.visualization.enable = True
        cfg.default_hooks.visualization.show = args.show
        if args.show:
            cfg.default_hooks.visualization.wait_time = args.wait_time
        cfg.default_hooks.visualization.out_dir = args.show_dir
        cfg.default_hooks.visualization.interval = args.interval

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    return cfg


def main():
    use_expandable_segments()
    args = parse_args()

    # load config
    cfg = Config.fromfile(args.config)

    # merge CLI arguments to config
    cfg = merge_args(cfg, args)
    if args.tf32:
        import torch
        torch.backends.cuda.matmul.fp32_precision = 'tf32'
    workers_note = None
    if not args.exact:
        workers_note = raise_num_workers(cfg, args.cfg_options)
        if args.amp:
            use_fused_optimizer(cfg)

    # set preprocess configs to model
    if 'preprocess_cfg' in cfg:
        cfg.model.setdefault('data_preprocessor',
                             cfg.get('preprocess_cfg', {}))

    # build the runner from config
    runner = Runner.from_cfg(cfg)
    if workers_note:
        runner.logger.info(workers_note)
    if args.grad_checkpoint:
        blocks = checkpoint_backbone(runner.model)
        runner.logger.info(f'Activation checkpointing: {blocks} backbone '
                           'blocks are recomputed in the backward pass.')
    if args.compile:
        options = {} if args.compile == 'default' else {'mode': args.compile}
        parts = compile_model(runner.model, **options)
        runner.logger.info(f'torch.compile ({args.compile}): '
                           f'{", ".join(parts)}')

    # start training
    runner.train()


if __name__ == '__main__':
    main()
