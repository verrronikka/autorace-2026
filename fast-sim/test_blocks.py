"""Run with the ROS 2 Jazzy environment sourced, no simulator or DDS needed."""
import itertools
import math
import unittest
from unittest.mock import Mock

from mission import Mission
from clearance import gap, route_margins


class TestBlocks(unittest.TestCase):
    def test_clusters(self):
        # All eight left/right orders, including RLR, at nonuniform spacings.
        for signs in itertools.product((-1, 1), repeat=3):
            with self.subTest(signs=signs):
                m = Mock()
                m.gp.side_effect = dict(block_lidar_priority=True, block_keep_s=4.0).get
                m.in_win.return_value = True
                m.odom = (0, 0, 0, 0)
                m.odom_t = 0
                m.lane_odom = m.slalom = dict(th=0, px=0, py=0)
                m.lane = [0, 0, 0, 0]
                m.block_layout, m.block_s0, m.s = None, None, 8.5
                m.blocks_trk, m.obs_mid = [], []
                m.obs = [(0.2, 0.5, 0.15, 8)] * 3

                def endpoint(x, y):
                    return math.atan2(y, x), math.hypot(y, x)

                for x, side in reversed(list(zip((0.3, 0.64, 1.07), signs))):
                    y = side * 0.16
                    m.obs_mid.append((*endpoint(x, y-0.08), *endpoint(x, y+0.08)))
                m.vote_block_side = Mission.vote_block_side
                for stamp in (0.01, 0.11, 0.21):
                    m.now.return_value = stamp
                    Mission.track_blocks(m)
                    tracks = sorted(m.blocks_trk, key=lambda k: k['s'])
                    self.assertIsNone(m.block_layout)
                    expected = signs if stamp == 0.21 else (0, 0, 0)
                    self.assertEqual(tuple(k['side'] for k in tracks), expected)
                for k, side in zip(tracks, signs):
                    self.assertLess(Mission.block_offset(m, k, 0.09, 0.24) * side, 0)

    def test_reject_jitter_duplicates_and_stale_votes(self):
        for times, values in [
            ((0, 0.1, 0.2), (-0.2, 0.2, -0.2)),
            ((0, 0.01, 0.02), (-0.2, -0.2, -0.2)),
            ((0, 0.1, 1), (-0.2, -0.2, -0.2)),
        ]:
            track = {}
            for stamp, value in zip(times, values):
                Mission.vote_block_side(track, value, stamp)
            self.assertNotIn("near_eta", track)

    def test_route_requires_body_inside_and_complete_path(self):
        parts = [('body', (0, 0, .08, .06))]
        blocks = [(1, .16), (.5, -.16), (0, .16)]
        samples = [(i, (x, 0., math.pi)) for i, x in enumerate((1.1, 1, .5, 0, -.2))]
        margin, sides = route_margins(samples, parts, blocks, (-.25, .25))
        self.assertAlmostEqual(margin, .19)
        self.assertEqual(sides, [True] * 3)
        with self.assertRaises(ValueError):
            route_margins(samples[:-1], parts, blocks, (-.25, .25))
        samples[3] = (3, (0, .21, math.pi))
        margin, sides = route_margins(samples, parts, blocks, (-.25, .25))
        self.assertLess(margin, 0)
        self.assertFalse(sides[-1])

    def test_bend_assist_wrap_and_fade(self):
        m = Mock()
        m.heading.return_value = -math.pi
        knots = [(1., math.pi), (2., math.pi), (3., math.pi + 1.)]
        for m.s in (0., 1., 3., 4.):
            self.assertAlmostEqual(Mission.bend_assist(m, .2, -.1, knots), -.1)
        m.s = 1.5
        self.assertAlmostEqual(Mission.bend_assist(m, .2, 0, knots), 0)
        m.s = 2.
        self.assertAlmostEqual(Mission.bend_assist(m, .2, 0, knots), .94 * .2)

    def test_margin(self):
        a = (0, 0, 0.20, 0.10)
        self.assertAlmostEqual(gap((0, 0, 0), a, (0.32, 0, 0.1, 0.1)), 0.02)
        self.assertLess(gap((0, 0, 0), a, (0.29, 0, 0.1, 0.1)), 0)


if __name__ == "__main__":
    unittest.main()
