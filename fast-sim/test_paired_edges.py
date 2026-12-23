"""Run with Jazzy and the simulation workspace sourced, no running ROS nodes."""
import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


ws = Path(os.environ.get("ROBOCAR_WS", Path.home() / "robocar"))
path = ws / "install/robocar_autorace/lib/robocar_autorace/perception.py"
spec = importlib.util.spec_from_file_location("perception_base", path)
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)

from paired_edges import paired_midpoint, PairedPerception


class TestPair(unittest.TestCase):
    def setUp(self):
        self.x = 0.13 + np.arange(408) / 400
        self.y = 0.55 - np.arange(440) / 400
        self.valid = np.ones((408, 440), dtype=bool)
        self.blocked = np.zeros_like(self.valid)
        self.circle = base.circle_from(0., 0., 0.)

    def stripe(self, y):
        return np.broadcast_to(np.abs(self.y - y) < 0.014, self.valid.shape).copy()

    def pair(self, yellow, white):
        return paired_midpoint(self.circle, yellow, white, self.valid, self.blocked,
                               self.x[0], self.y[0], 400., 0.65)

    def test_white_left_yellow_right(self):
        pair = self.pair(self.stripe(-0.385), self.stripe(0.285))
        self.assertEqual(pair[3], 'WY')
        self.assertAlmostEqual(pair[1], -0.05, delta=0.005)

    def test_reversed_colours_and_opposite_shift(self):
        pair = self.pair(self.stripe(0.385), self.stripe(-0.285))
        self.assertEqual(pair[3], 'YW')
        self.assertAlmostEqual(pair[1], 0.05, delta=0.005)

    def test_white_line_just_inside_yellow_tape(self):
        pair = self.pair(self.stripe(0.375), self.stripe(0.335) | self.stripe(-0.335))
        self.assertAlmostEqual(pair[1], 0.0, delta=0.005)

    def test_ambiguous_colours_and_noisy_pixels(self):
        two_sides = self.stripe(-0.335) | self.stripe(0.335)
        self.assertIsNone(self.pair(two_sides, two_sides))
        noise = np.zeros_like(self.valid)
        noise[:, 86] = True
        self.assertIsNone(self.pair(noise, self.stripe(-0.335)))

    def test_one_side_and_bad_width(self):
        y = self.stripe(-0.335)
        self.assertIsNone(self.pair(y, np.zeros_like(y)))
        self.assertIsNone(self.pair(y, self.stripe(0.17)))

    def test_lidar_shadow_and_cross_line(self):
        y, w = self.stripe(-0.335), self.stripe(0.335)
        self.blocked[:, 310:360] = True
        self.assertIsNone(self.pair(y, w))
        self.blocked[:] = False
        bar = np.zeros_like(y)
        bar[115:135] = True
        self.assertIsNone(self.pair(bar, w))
        self.assertIsNone(self.pair(y, bar))

    def test_measured_shift_and_dropout(self):
        node = PairedPerception.__new__(PairedPerception)
        node.obs_corridor_full = self.blocked
        node.gp = lambda name: 400
        node.pair_masks = self.stripe(-0.395), self.stripe(0.275), self.valid
        def analyze(q):
            lane = [1., 0.55, 0., 0., 0., q, 0.65, 1., 0., *self.circle]
            dbg = (None,) * 8 + (self.circle, 0.55)
            with patch.object(base.Perception, "analyze_bev", return_value=(lane, [], dbg)), \
                    patch.object(base.Perception, "get_logger"):
                return node.analyze_bev(None, 440, 408, self.x, self.y)[0]
        self.assertAlmostEqual(analyze(0.6)[2], -0.035, places=5)
        self.assertEqual(analyze(0.3)[2], 0.)
        node.pair_masks = self.stripe(-0.395), np.zeros_like(self.valid), self.valid
        self.assertEqual(analyze(0.6)[2], 0.)


if __name__ == "__main__":
    unittest.main()
