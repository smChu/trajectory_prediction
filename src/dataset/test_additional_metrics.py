"""Analytical jerk and temporal ID-switch checks for saved-output metrics."""
import unittest

import numpy as np

from src.dataset.additional_metrics import average_jerk, count_switches, matches


class AdditionalMetricsTests(unittest.TestCase):
    def test_jerk_of_constant_velocity_and_cubic_motion(self):
        fps = 10.
        t = np.arange(1, 13) / fps
        self.assertAlmostEqual(average_jerk(np.column_stack((2*t, 3*t)), fps), 0., places=9)
        # x=t^3/6, y=2*t^3/6 has constant jerk (1, 2).
        self.assertAlmostEqual(average_jerk(np.column_stack((t**3/6, t**3/3)), fps), np.sqrt(5), places=9)
        with self.assertRaises(ValueError):
            average_jerk(np.zeros((11, 2)), fps)

    def test_iou_matching_is_one_to_one_and_respects_threshold(self):
        targets = [(1, [0, 0, 10, 10]), (2, [30, 0, 10, 10])]
        observations = [{'track_id': 7, 'bbox_tlwh': [0, 0, 10, 10]},
                        {'track_id': 8, 'bbox_tlwh': [31, 0, 10, 10]},
                        {'track_id': 9, 'bbox_tlwh': [200, 0, 10, 10]}]
        self.assertEqual(matches(targets, observations, .5), [(1, 7), (2, 8)])
        self.assertEqual(matches(targets, observations, .9), [(1, 7)])

    def test_switch_compares_same_gt_across_gaps_and_resets_per_video(self):
        frames = [[(1, 20), (2, 1)], [], [(1, 20)], [(1, 30)], [], [(1, 20)]]
        self.assertEqual(count_switches(frames), 2)
        self.assertEqual(count_switches([[(1, 30)]]), 0)


if __name__ == '__main__':
    unittest.main()
