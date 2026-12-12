# Copyright (c) OpenMMLab. All rights reserved.
from itertools import product
from unittest import TestCase

import numpy as np

from mmpose.codecs.utils import refine_keypoints


def _refine_reference(keypoints, heatmaps):
    """refine_keypoints one keypoint at a time, as before it was vectorized."""
    N, K = keypoints.shape[:2]
    H, W = heatmaps.shape[1:]
    for n, k in product(range(N), range(K)):
        x, y = keypoints[n, k, :2].astype(int)
        if 1 < x < W - 1 and 0 < y < H:
            dx = heatmaps[k, y, x + 1] - heatmaps[k, y, x - 1]
        else:
            dx = 0.
        if 1 < y < H - 1 and 0 < x < W:
            dy = heatmaps[k, y + 1, x] - heatmaps[k, y - 1, x]
        else:
            dy = 0.
        keypoints[n, k] += np.sign([dx, dy], dtype=np.float32) * 0.25
    return keypoints


class TestRefineKeypoints(TestCase):

    def test_same_as_reference(self):
        rng = np.random.default_rng(0)
        K, H, W = 17, 64, 48
        heatmaps = rng.random((K, H, W)).astype(np.float32)
        # ties, so that some differences are zero
        heatmaps[:, :, 10:12] = 0.5
        for N in (1, 3):
            kpts = np.stack([
                rng.integers(-1, W + 1, (N, K)),
                rng.integers(-1, H + 1, (N, K))
            ],
                            axis=-1).astype(np.float32)
            kpts[0, :4] = [[-1, -1], [0, 5], [W - 1, H - 1], [1, 1]]
            kpts += rng.random(kpts.shape).astype(np.float32) * 0.9
            out = refine_keypoints(kpts.copy(), heatmaps)
            ref = _refine_reference(kpts.copy(), heatmaps)
            self.assertEqual(out.dtype, ref.dtype)
            np.testing.assert_array_equal(out, ref)
