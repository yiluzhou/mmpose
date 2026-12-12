# Copyright (c) OpenMMLab. All rights reserved.
import copy
from unittest import TestCase

import torch
import torch.nn as nn

from mmpose.utils.compile import compile_model


class _Backbone(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        return (self.bn(self.conv(x)).relu(), )


class _Head(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(8, 4, 1)

    def forward(self, feats):
        return self.conv(feats[-1])


class _Model(nn.Module):

    def __init__(self):
        super().__init__()
        self.backbone = _Backbone()
        self.head = _Head()
        self.data_preprocessor = nn.Identity()

    def forward(self, x):
        return self.head(self.backbone(x))


class TestCompileModel(TestCase):

    def test_compile_model(self):
        torch.manual_seed(0)
        model = _Model()
        ref = copy.deepcopy(model)
        keys = list(model.state_dict())
        # The eager backend runs the captured graphs as they are, so the
        # results must match exactly.
        names = compile_model(model, backend='eager')
        self.assertEqual(names, ['backbone', 'head'])
        self.assertEqual(list(model.state_dict()), keys)
        self.assertEqual(compile_model(model, backend='eager'), [])

        x = torch.randn(2, 3, 8, 8)
        out, out_ref = model(x), ref(x)
        torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
        out.sum().backward()
        out_ref.sum().backward()
        for p, q in zip(model.parameters(), ref.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
        for a, b in zip(model.buffers(), ref.buffers()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

        # A deep copy (as for EMA) runs the compiled code with its own
        # weights.
        copied = copy.deepcopy(model)
        with torch.no_grad():
            for p in copied.parameters():
                p.mul_(0.5)
        self.assertIs(copied.backbone.forward.__self__, copied.backbone)
        copied_ref = copy.deepcopy(ref)
        with torch.no_grad():
            for p in copied_ref.parameters():
                p.mul_(0.5)
        torch.testing.assert_close(copied(x), copied_ref(x), rtol=0, atol=0)

        # Other options for an already compiled class are refused.
        with self.assertRaises(ValueError):
            compile_model(_Model(), backend='aot_eager')
