# Copyright (c) OpenMMLab. All rights reserved.
"""Activation checkpointing for any backbone, with unchanged results."""
import types
from typing import List

import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.checkpoint import checkpoint


class _KeepNormStats:
    """Restore the running statistics of normalization layers after a
    recomputation, so that they are updated once per step, as without
    checkpointing."""

    def __init__(self, norms: List[nn.Module]):
        self.norms = norms
        self.saved: list = []

    def __enter__(self):
        self.saved = [[
            b.clone() if b is not None else None
            for b in (m.running_mean, m.running_var, m.num_batches_tracked)
        ] for m in self.norms]

    def __exit__(self, *exc):
        for m, saved in zip(self.norms, self.saved):
            buffers = (m.running_mean, m.running_var, m.num_batches_tracked)
            for b, s in zip(buffers, saved):
                if b is not None:
                    b.copy_(s)
        self.saved = []
        return False


class _NoContext:

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _checkpointed_forward(self, *args, **kwargs):
    forward = self.__dict__['_ckpt_forward']
    if not (self.training and any(p.requires_grad for p in self.parameters())):
        return forward(*args, **kwargs)
    norms = self.__dict__['_ckpt_norms']

    def contexts():
        return _NoContext(), _KeepNormStats(norms)

    return checkpoint(
        forward,
        *args,
        use_reentrant=False,
        preserve_rng_state=True,
        context_fn=contexts,
        **kwargs)


def _blocks(root: nn.Module) -> List[nn.Module]:
    """The elements of the outermost ``Sequential`` and ``ModuleList``
    containers below ``root``: residual blocks, stages, transformer layers."""
    found: List[nn.Module] = []

    def visit(module):
        for child in module.children():
            if isinstance(child,
                          (nn.Sequential, nn.ModuleList)) and len(child) > 1:
                found.extend(m for m in child if isinstance(m, nn.Module))
            else:
                visit(child)

    visit(root)
    return found


def checkpoint_backbone(model: nn.Module) -> int:
    """Recompute the backbone's activations in the backward pass instead of
    keeping them.

    Wraps the blocks of ``model.backbone`` (residual blocks, stages,
    transformer layers: the elements of its outermost ``Sequential`` and
    ``ModuleList`` containers) with :func:`torch.utils.checkpoint.checkpoint`.
    Only the inputs of each block are kept from the forward pass; its inner
    activations are computed again during the backward pass. This saves
    much of the training memory for some extra time.

    The results do not change: the random state is restored for the
    recomputation, and the running statistics of batch normalization layers
    are restored after it, so that they are updated once per step. The
    model's parameters, buffers and state dict are unchanged. Blocks are
    run normally in evaluation mode and without gradients.

    Args:
        model (nn.Module): The model, or a wrapper with ``module``.

    Returns:
        int: The number of blocks wrapped.
    """
    model = getattr(model, 'module', model)
    backbone = getattr(model, 'backbone', None)
    if backbone is None:
        return 0
    count = 0
    for block in _blocks(backbone):
        if '_ckpt_forward' in block.__dict__ or not any(
                True for _ in block.parameters()):
            continue
        block.__dict__['_ckpt_forward'] = block.forward
        block.__dict__['_ckpt_norms'] = [
            m for m in block.modules()
            if isinstance(m, _BatchNorm) and m.track_running_stats
        ]
        block.forward = types.MethodType(_checkpointed_forward, block)
        count += 1
    return count
