# Copyright (c) OpenMMLab. All rights reserved.
from unittest import TestCase
from unittest.mock import patch

from mmengine.config import Config

from mmpose.utils import raise_num_workers


def _cfg(train=2, val=2, test=2):
    return Config(
        dict(
            train_dataloader=dict(num_workers=train, batch_size=64),
            val_dataloader=dict(num_workers=val, batch_size=32),
            test_dataloader=dict(num_workers=test, batch_size=32)))


class TestRaiseNumWorkers(TestCase):

    def _run(self, cfg, options=None, cpus=(20, 1), mem=100.0):
        with patch('mmpose.utils.workers._cpus_per_process',
                   return_value=cpus), \
                patch('mmpose.utils.workers._available_memory_gb',
                      return_value=mem):
            return raise_num_workers(cfg, options)

    def test_raises_to_the_limit(self):
        cfg = _cfg()
        note = self._run(cfg)
        self.assertEqual(cfg.train_dataloader.num_workers, 8)
        self.assertEqual(cfg.val_dataloader.num_workers, 8)
        self.assertEqual(cfg.test_dataloader.num_workers, 8)
        self.assertIn('train_dataloader 2 -> 8', note)

    def test_only_raises(self):
        cfg = _cfg(train=10, val=0)
        self._run(cfg, cpus=(20, 1))
        self.assertEqual(cfg.train_dataloader.num_workers, 10)
        # no workers (debugging) stays without workers
        self.assertEqual(cfg.val_dataloader.num_workers, 0)

    def test_cores_per_process(self):
        cfg = _cfg()
        self._run(cfg, cpus=(5, 4))
        self.assertEqual(cfg.train_dataloader.num_workers, 4)
        cfg = _cfg()
        self.assertIsNone(self._run(cfg, cpus=(2, 8)))
        self.assertEqual(cfg.train_dataloader.num_workers, 2)

    def test_memory(self):
        # 8 GB available: 4 workers fit, the training loader gets them
        cfg = _cfg()
        self._run(cfg, mem=8.0)
        self.assertEqual(cfg.train_dataloader.num_workers, 4)
        self.assertEqual(cfg.val_dataloader.num_workers, 2)
        # never fewer than the config's own
        cfg = _cfg()
        self._run(cfg, mem=1.0)
        self.assertEqual(cfg.train_dataloader.num_workers, 2)

    def test_given_on_command_line(self):
        cfg = _cfg()
        self._run(cfg, {'train_dataloader.num_workers': 2})
        self.assertEqual(cfg.train_dataloader.num_workers, 2)
        self.assertEqual(cfg.val_dataloader.num_workers, 8)
