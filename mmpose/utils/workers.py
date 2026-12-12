# Copyright (c) OpenMMLab. All rights reserved.
"""Choose the number of data loader workers for the machine."""
import os
import os.path as osp
from typing import Optional, Tuple


def _cpus_per_process() -> Tuple[int, int]:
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


def _available_memory_gb() -> Optional[float]:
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


def raise_num_workers(cfg,
                      cfg_options: Optional[dict] = None) -> Optional[str]:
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
    available memory. It is left as it is when the config has no workers,
    and for loaders whose count is set in ``cfg_options`` (the
    ``--cfg-options`` of the tools).

    Args:
        cfg (Config): The config, changed in place.
        cfg_options (dict, optional): Options given on the command line.

    Returns:
        str or None: What was changed, for the log.
    """
    given = {
        key.split('.')[0]
        for key in (cfg_options or {}) if key.split('.')[-1] == 'num_workers'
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
