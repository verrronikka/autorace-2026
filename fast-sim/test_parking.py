"""Parking logic and geometry checks, no simulator required."""
import math
import unittest
from unittest.mock import Mock
from types import SimpleNamespace

from check_parking import inside
from mission import Mission, parking_choice


class TestParking(unittest.TestCase):
    def test_both_cells_at_different_approach_angles_and_starts(self):
        for marker, free, target in ((13.126, 2, 13.674), (13.674, 1, 13.126)):
            for station in (12.61, 12.87, 13.06):
                for angle in (-0.19, 0., 0.14):
                    with self.subTest(marker=marker, station=station, angle=angle):
                        x = marker - station
                        def ray(dx):
                            return math.atan2(.68, x+dx) - angle, math.hypot(.68, x+dx)
                        robot = SimpleNamespace(
                            yaw_un=angle/1.125, park={'yaw0': 0.}, gp=lambda _: 1.125,
                            obs=[(.9, math.hypot(.65, x-.06), .13, 6)],
                            obs_mid=[(*ray(-.06), *ray(.06))])
                        measured = Mission.marker_search(robot) + station
                        cell, goal = parking_choice([measured, measured+.01, measured-.01],
                                                    13.40, .548)
                        self.assertEqual(cell, free)
                        self.assertAlmostEqual(goal, target)

    def test_reject_inconsistent_or_ambiguous_observations(self):
        for votes in ([], [13.13]*2, [13.4]*3, [13.7, 13.1, 13.7],
                      [13.7, math.nan, 13.7], [12.5]*3):
            self.assertIsNone(parking_choice(votes, 13.40, .548))

    def test_wait_for_independent_scans_before_aligning(self):
        m = Mock()
        m.gp.side_effect = dict(park_split_s=13.40, park_cell_dx=.548,
                                park_timeout_s=12., s_park=(12.15, 14.)).get
        m.state, m.t_state, m.s = 'PARK_SEARCH', 0., 13.00
        m.park = dict(cls=[], origin=None, vote_t=0., last_scan=0)
        m.obs = []
        m.dist_from.return_value = .03
        m.marker_search.return_value = .64
        for stamp, m.scan_no in ((.1, 1), (.2, 1), (.3, 1), (.5, 2)):
            m.now.return_value = stamp
            Mission.step_park(m)
            m.set_state.assert_not_called()
            m.lane_follow.assert_not_called()
        self.assertEqual(len(m.park['cls']), 2)
        m.now.return_value, m.scan_no = .8, 3
        Mission.step_park(m)
        m.set_state.assert_called_once_with('PARK_ALIGN')
        self.assertEqual(m.park['free'], 1)
        self.assertAlmostEqual(m.park['dx'], .092)

    def test_missing_or_multiple_markers(self):
        for count in (0, 2):
            m = SimpleNamespace(park={'yaw0': 0.}, yaw_un=0., gp=lambda _: 1.125,
                                obs=[(1.3, .7, .12, 8)] * count,
                                obs_mid=[(1.2, .75, 1.4, .72)] * count)
            self.assertIsNone(Mission.marker_search(m))

    def test_wheel_crosses_edge_even_if_axle_is_inside(self):
        wheel = (0., -.10, .04, .01)
        bounds = (-1.06, .43, -.54, 1.13)
        self.assertAlmostEqual(inside((-.80, .76, math.pi/2), wheel, bounds), .15)
        self.assertLess(inside((-.58, .76, math.pi/2), wheel, bounds), 0)


if __name__ == '__main__':
    unittest.main()
