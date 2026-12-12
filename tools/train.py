# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import os.path as osp
import sys

from mmengine.config import Config, DictAction
from mmengine.runner import Runner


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


def _cpus_per_process():
    """CPU cores available to each training process of this machine."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    local = os.environ.get('LOCAL_WORLD_SIZE') or os.environ.get(
        'SLURM_NTASKS_PER_NODE') or '1'
    try:
        local = max(1, int(local.split('(')[0]))
    except ValueError:
        local = 1
    return max(1, cpus // local), local


def _available_memory_gb():
    """Memory this process may still use: the smaller of the system's available
    memory and the room left under a cgroup (container, systemd scope)
    limit."""
    avail = None
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                if line.startswith('MemAvailable:'):
                    avail = int(line.split()[1]) / 2**20
                    break
    except OSError:
        return None
    try:
        with open('/proc/self/cgroup') as f:
            path = f.read().strip().split('::')[-1]
        base = '/sys/fs/cgroup' + path
        while base.startswith('/sys/fs/cgroup'):
            try:
                with open(osp.join(base, 'memory.max')) as f:
                    limit = f.read().strip()
                with open(osp.join(base, 'memory.current')) as f:
                    used = int(f.read())
                if limit != 'max':
                    room = (int(limit) - used) / 2**30
                    avail = room if avail is None else min(avail, room)
            except (OSError, ValueError):
                pass
            if base == '/sys/fs/cgroup':
                break
            base = osp.dirname(base)
    except OSError:
        pass
    return avail


# Upper bound of data loader workers set automatically, and the host memory
# assumed per worker when checking that they fit.
MAX_AUTO_WORKERS = 8
GB_PER_WORKER = 1.0


def raise_num_workers(cfg, args):
    """Use more data loader workers than the config sets, if the machine has
    the cores and memory for them.

    Many configs use two workers per GPU, which is often too few to keep a
    GPU busy: the training then waits for its data. More workers do not
    change what the pipeline does; the random augmentations of a sample are
    drawn by another worker, so a run differs only as it would with another
    random seed. For validation and testing the results are the same.

    The count is only raised, to at most ``MAX_AUTO_WORKERS`` and to the
    CPU cores per training process minus one for the process itself, and
    only as far as ``GB_PER_WORKER`` per worker fits into half of the
    available memory. It is left as it is with ``--exact``, when the config
    has no workers, and when ``--cfg-options`` sets it.
    """
    if getattr(args, 'exact', False):
        return None
    given = {
        key.split('.')[0]
        for key in (args.cfg_options or {})
        if key.split('.')[-1] == 'num_workers'
    }
    cpus, local = _cpus_per_process()
    target = min(MAX_AUTO_WORKERS, cpus - 1)
    mem = _available_memory_gb()
    # workers that fit into half of the available memory, for all training
    # processes of this machine; the training loader comes first, and the
    # validation loader's workers may live at the same time
    room = None if mem is None else int(mem / 2 / GB_PER_WORKER / local)
    changed = []
    for name in ('train_dataloader', 'val_dataloader', 'test_dataloader'):
        loader = cfg.get(name)
        if not loader:
            continue
        workers = loader.get('num_workers', 0)
        new = workers
        if workers and name not in given and workers < target:
            new = target if room is None else min(target, max(workers, room))
        if room is not None and name != 'test_dataloader':
            room -= new
        if new > workers:
            loader.num_workers = new
            changed.append(f'{name} {workers} -> {new}')
    if not changed:
        return None
    return ('Data loader workers raised for speed: ' + ', '.join(changed) +
            '. Use --exact or --cfg-options <loader>.num_workers=N to keep '
            'a count.')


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
        '--exact',
        action='store_true',
        help='keep everything that changes results, even within random '
        'variation, as in the config: the number of data loader workers is '
        'not raised')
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
    workers_note = raise_num_workers(cfg, args)

    # set preprocess configs to model
    if 'preprocess_cfg' in cfg:
        cfg.model.setdefault('data_preprocessor',
                             cfg.get('preprocess_cfg', {}))

    # build the runner from config
    runner = Runner.from_cfg(cfg)
    if workers_note:
        runner.logger.info(workers_note)

    # start training
    runner.train()


if __name__ == '__main__':
    main()
