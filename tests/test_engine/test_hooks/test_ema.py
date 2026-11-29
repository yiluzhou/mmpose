# Copyright (c) OpenMMLab. All rights reserved.
import copy
import math
import unittest
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.nn as nn
from mmengine.model import BaseAveragedModel

from mmpose.engine.hooks import ExpMomentumEMA


class _Ref(ExpMomentumEMA):
    """The update of MMEngine's BaseAveragedModel with ``avg_func``, one tensor
    at a time."""

    def update_parameters(self, model):
        src = (
            model.state_dict()
            if self.update_buffers else dict(model.named_parameters()))
        if self.steps == 0:
            for k, p_avg in self.avg_parameters.items():
                p_avg.data.copy_(src[k].data)
        elif self.steps % self.interval == 0:
            for k, p_avg in self.avg_parameters.items():
                if p_avg.dtype.is_floating_point:
                    momentum = (1 - self.momentum) * math.exp(
                        -float(1 + self.steps) / self.gamma) + self.momentum
                    p_avg.data.mul_(1 - momentum).add_(
                        src[k].data, alpha=momentum)
        if not self.update_buffers:
            for b_avg, b_src in zip(self.module.buffers(), model.buffers()):
                b_avg.data.copy_(b_src.data)
        self.steps += 1


def _model():
    return nn.Sequential(
        nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.ReLU(), nn.Conv2d(8, 4, 1))


class TestExpMomentumEMA(TestCase):

    def test_same_as_per_tensor_update(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            for update_buffers in (False, True):
                torch.manual_seed(0)
                model = _model().to(device)
                ema = ExpMomentumEMA(
                    copy.deepcopy(model), update_buffers=update_buffers)
                ref = _Ref(copy.deepcopy(model), update_buffers=update_buffers)
                for _ in range(5):
                    with torch.no_grad():
                        for p in model.parameters():
                            p.add_(torch.randn_like(p))
                        model[1].running_mean.add_(1)
                        model[1].num_batches_tracked.add_(1)
                    ema.update_parameters(model)
                    ref.update_parameters(model)
                for (k, a), b in zip(ema.module.state_dict().items(),
                                     ref.module.state_dict().values()):
                    self.assertTrue(torch.equal(a, b), (device, k))

    @unittest.skipIf(not hasattr(BaseAveragedModel, 'avg_func_foreach'),
                     'MMEngine without avg_func_foreach')
    def test_foreach_is_used(self):
        model = _model()
        ema = ExpMomentumEMA(copy.deepcopy(model))
        with patch.object(
                ExpMomentumEMA, 'avg_func', side_effect=AssertionError):
            for _ in range(3):
                ema.update_parameters(model)
