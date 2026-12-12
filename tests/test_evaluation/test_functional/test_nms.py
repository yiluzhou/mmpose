# Copyright (c) OpenMMLab. All rights reserved.
from unittest import TestCase

import numpy as np
import torch

from mmpose.evaluation.functional.nms import nearby_joints_nms, nms_torch


class TestNearbyJointsNMS(TestCase):

    def test_nearby_joints_nms(self):

        kpts_db = []
        keep_pose_inds = nearby_joints_nms(
            kpts_db, 0.05, score_per_joint=True, max_dets=1)
        self.assertEqual(len(keep_pose_inds), 0)

        kpts_db = []
        for _ in range(5):
            kpts_db.append(
                dict(keypoints=np.random.rand(3, 2), score=np.random.rand(3)))
        keep_pose_inds = nearby_joints_nms(
            kpts_db, 0.05, score_per_joint=True, max_dets=1)
        self.assertEqual(len(keep_pose_inds), 1)
        self.assertLess(keep_pose_inds[0], 5)

        kpts_db = []
        for _ in range(5):
            kpts_db.append(
                dict(keypoints=np.random.rand(3, 2), score=np.random.rand()))
        keep_pose_inds = nearby_joints_nms(
            kpts_db, 0.05, num_nearby_joints_thr=2)
        self.assertLessEqual(len(keep_pose_inds), 5)
        self.assertGreater(len(keep_pose_inds), 0)

        with self.assertRaises(AssertionError):
            _ = nearby_joints_nms(kpts_db, 0, num_nearby_joints_thr=2)

        with self.assertRaises(AssertionError):
            _ = nearby_joints_nms(kpts_db, 0.05, num_nearby_joints_thr=3)


class TestNMSTorch(TestCase):

    def test_nms_torch(self):
        bboxes = torch.tensor([[0, 0, 3, 3], [1, 0, 3, 3], [4, 4, 6, 6]],
                              dtype=torch.float32)

        scores = torch.tensor([0.9, 0.8, 0.7])

        expected_result = torch.tensor([0, 2])
        result = nms_torch(bboxes, scores, threshold=0.5)
        self.assertTrue(torch.equal(result, expected_result))

        expected_result = [torch.tensor([0, 1]), torch.tensor([2])]
        result = nms_torch(bboxes, scores, threshold=0.5, return_group=True)
        for res_out, res_expected in zip(result, expected_result):
            self.assertTrue(torch.equal(res_out, res_expected))


def _oks_iou_reference(g, d, a_g, a_d, sigmas=None, vis_thr=None):
    """oks_iou one instance at a time, as before it was vectorized."""
    if sigmas is None:
        sigmas = np.array([
            .26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07,
            .87, .87, .89, .89
        ]) / 10.0
    vars = (sigmas * 2)**2
    xg, yg, vg = g[0::3], g[1::3], g[2::3]
    ious = np.zeros(len(d), dtype=np.float32)
    for n_d in range(0, len(d)):
        xd, yd, vd = d[n_d, 0::3], d[n_d, 1::3], d[n_d, 2::3]
        dx = xd - xg
        dy = yd - yg
        e = (dx**2 + dy**2) / vars / ((a_g + a_d[n_d]) / 2 + np.spacing(1)) / 2
        if vis_thr is not None:
            ind = list((vg > vis_thr) & (vd > vis_thr))
            e = e[ind]
        ious[n_d] = np.sum(np.exp(-e)) / len(e) if len(e) != 0 else 0.0
    return ious


class TestOKSIoU(TestCase):

    def test_same_as_reference(self):
        from mmpose.evaluation.functional.nms import oks_iou
        rng = np.random.default_rng(0)
        for n in (0, 1, 7, 50):
            for dtype in (np.float32, np.float64):
                kpts = (rng.random((n + 1, 17, 3)) * 100).astype(dtype)
                kpts[..., 2] = rng.random((n + 1, 17))
                flat = kpts.reshape(n + 1, -1)
                areas = rng.random(n + 1) * 5000
                for vis_thr in (None, 0.3):
                    args = (flat[0], flat[1:], areas[0], areas[1:], None,
                            vis_thr)
                    np.testing.assert_array_equal(
                        oks_iou(*args), _oks_iou_reference(*args))
