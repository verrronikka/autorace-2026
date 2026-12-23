"""Run with the ROS 2 Jazzy environment sourced, no simulator or DDS needed."""
import math
import unittest
from unittest.mock import Mock

from mission import Mission
from clearance import gap


class TestBlocks(unittest.TestCase):
    def test_clusters(self):
        for eta, expected in ((-0.16, -1), (0.16, 1)):
            with self.subTest(eta=eta):
                m = Mock()
                m.gp.side_effect = dict(block_lidar_priority=True, block_keep_s=4.0).get
                m.in_win.return_value = True
                m.odom = (0, 0, 0, 0)
                m.odom_t = 0
                m.lane_odom = dict(th=0, px=0, py=0)
                m.obs = [(0.2, 0.5, 0.15, 8)]

                def endpoint(y):
                    return math.atan2(y, 0.5), math.hypot(y, 0.5)

                m.obs_mid = [(*endpoint(eta-0.08), *endpoint(eta+0.08))]
                m.lane = [0, 0, 0, 0]
                m.block_layout, m.block_s0, m.s = "alt", 9.0, 8.5
                m.blocks_trk = []
                m.vote_block_side = Mission.vote_block_side
                for stamp in (0.01, 0.11, 0.21):
                    m.now.return_value = stamp
                    Mission.track_blocks(m)
                    self.assertEqual(m.blocks_trk[0]["side"], expected if stamp == 0.21 else 1)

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

    def test_margin(self):
        a = (0, 0, 0.20, 0.10)
        self.assertAlmostEqual(gap((0, 0, 0), a, (0.32, 0, 0.1, 0.1)), 0.02)
        self.assertLess(gap((0, 0, 0), a, (0.29, 0, 0.1, 0.1)), 0)


if __name__ == "__main__":
    unittest.main()
