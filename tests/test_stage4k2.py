import tempfile
import unittest
from pathlib import Path

import numpy as np

from curriculum.stage4k2 import Draws


class DrawTests(unittest.TestCase):
    def test_repeat_and_boundaries(self):
        cfg = dict(prefix=3, pivot=4, late=5, steps=6, sac=dict(batch_size=3))
        m = Draws(cfg)
        for t in range(4, 7):
            m.observe(np.array([2, 2, t-1]), t)
        self.assertEqual(m.count[:, 2].tolist(), [2, 2, 2])
        self.assertEqual(m.when[:, 2].tolist(), [8, 10, 12])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"meter.npz"
            m.check(Draws(cfg).load(file, m.save(file)))

    def test_invalid_read(self):
        cfg = dict(prefix=3, pivot=4, late=5, steps=6, sac=dict(batch_size=3))
        with self.assertRaises((ValueError, RuntimeError, AssertionError)):
            Draws(cfg).observe(np.array([0, 1, 4]), 4)
