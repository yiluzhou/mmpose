# Copyright (c) OpenMMLab. All rights reserved.
import copy
from unittest import TestCase

import torch
import torch.nn as nn

from mmpose.models.backbones import ResNet
from mmpose.utils.checkpoint import checkpoint_backbone


class _Model(nn.Module):

    def __init__(self):
        super().__init__()
        self.backbone = ResNet(depth=18, out_indices=(3, ))
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Conv2d(512, 4, 1))

    def forward(self, x):
        return self.head(self.backbone(x)[-1]).mean()


class TestCheckpointBackbone(TestCase):

    def _step(self, model, x):
        torch.manual_seed(1)
        loss = model(x)
        loss.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        buffers = [b.clone() for b in model.buffers()]
        return loss.detach(), grads, buffers

    def test_same_results(self):
        torch.manual_seed(0)
        ref = _Model().train()
        model = copy.deepcopy(ref)
        n = checkpoint_backbone(model)
        self.assertGreater(n, 4)
        x = torch.randn(2, 3, 64, 48)
        for _ in range(2):
            a = self._step(ref, x)
            b = self._step(model, x)
            self.assertTrue(torch.equal(a[0], b[0]))
            for g, h in zip(a[1], b[1]):
                self.assertTrue(torch.equal(g, h))
            # running statistics updated once per step
            for u, v in zip(a[2], b[2]):
                self.assertTrue(torch.equal(u, v))
        self.assertEqual(
            list(ref.state_dict().keys()), list(model.state_dict().keys()))

    def test_deepcopy_and_eval(self):
        model = _Model()
        checkpoint_backbone(model)
        clone = copy.deepcopy(model)
        block = clone.backbone.layer1[0]
        # the copy's blocks run the copy's own layers
        self.assertIs(block.__dict__['_ckpt_forward'].__self__, block)
        self.assertIs(block.forward.__self__, block)
        with torch.no_grad():
            model.eval()
            clone.eval()
            x = torch.randn(1, 3, 64, 48)
            self.assertTrue(torch.equal(model(x), clone(x)))
        # wrapping twice does nothing
        self.assertEqual(checkpoint_backbone(model), 0)
