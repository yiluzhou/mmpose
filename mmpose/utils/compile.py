# Copyright (c) OpenMMLab. All rights reserved.
"""Compile the tensor parts of a pose model with ``torch.compile``."""
import types
from typing import Callable, Dict, List

import torch
import torch.nn as nn

# One compiled function per module class, shared by all instances (the
# model and its EMA copy), called with the instance as first argument.
_COMPILED: Dict[type, Callable] = {}
_OPTIONS: Dict[type, dict] = {}


def _compiled_forward(self, *args, **kwargs):
    return _COMPILED[type(self)](self, *args, **kwargs)


def compile_model(model: nn.Module, **options) -> List[str]:
    """Compile the forward passes of the backbone, neck and head.

    MMPose models pass data samples, dictionaries of targets and metainfo
    between their parts, which ``torch.compile`` cannot capture in one graph.
    The backbone, the neck and the head's ``forward`` work on tensors only,
    and hold almost all of the computation; this compiles those three and
    leaves the losses, target assignment and decoding in Python.

    The parameters, buffers and state dict keys are unchanged, so
    checkpoints load with or without compilation. Copies of the model made
    with :func:`copy.deepcopy`, such as EMA models, use the same compiled
    code with their own weights.

    Args:
        model (nn.Module): The model, or a wrapper with ``module``.
        **options: Keyword arguments of :func:`torch.compile`.

    Returns:
        list[str]: The names of the parts that were compiled.
    """
    model = getattr(model, 'module', model)
    names = []
    for name in ('backbone', 'neck', 'head'):
        part = getattr(model, name, None)
        if not isinstance(part, nn.Module) or '_compiled' in part.__dict__:
            continue
        cls = type(part)
        if cls not in _COMPILED:
            _COMPILED[cls] = torch.compile(cls.forward, **options)
            _OPTIONS[cls] = options
        elif _OPTIONS[cls] != options:
            raise ValueError(f'{cls.__name__} was already compiled with '
                             f'other options: {_OPTIONS[cls]}')
        part.__dict__['_compiled'] = True
        part.forward = types.MethodType(_compiled_forward, part)
        names.append(name)
    return names
