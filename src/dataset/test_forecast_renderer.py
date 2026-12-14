"""Rendering must not change forecasts and cached geometry must expire safely."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from src.dataset import forecast


def packet():
    return dict(frame_idx=20, track_id=1, current_position=[30., 40.],
                predictions=[dict(frame_idx=20+i, offset=i,
                                  predicted_position=[30.+i, 40.+i/2],
                                  predicted_covariance=np.diag([1., 2., .1, .2, .01]).tolist())
                             for i in range(1, 13)])


class ForecastRendererTests(unittest.TestCase):
    def test_hidden_covariance_contours_are_not_computed(self):
        item = packet()
        before = deepcopy(item)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch.object(forecast, 'uncertainty_ellipse', side_effect=AssertionError('Hidden contour computed')):
            counts = forecast.draw_forecasts(frame, [item], np.eye(3))
        self.assertEqual(counts['predictions'], 12)
        self.assertEqual(counts['ellipses'], 0)
        self.assertTrue(frame.any())
        self.assertEqual(item, before)

    def test_frozen_snapshot_reuses_projection_and_preserves_pixels(self):
        item = packet()
        renderer = forecast.ForecastRenderer(np.eye(3))
        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(3)]
        with patch.object(forecast, 'ground_to_pixels', wraps=forecast.ground_to_pixels) as project:
            first = renderer.draw(frames[0], [item], label='EKF')
            # GT is independent and may append while forecast geometry is frozen.
            item['gt_path'] = [{'frame_idx': 21, 'bottom_center_pixel': [33., 41.]}]
            second = renderer.draw(frames[1], [item], label='EKF')
            self.assertEqual(project.call_count, 1)
        reference = forecast.draw_forecasts(frames[2], [item], np.eye(3), label='EKF')
        self.assertEqual(first, second)
        self.assertEqual(first, reference)
        np.testing.assert_array_equal(frames[0], frames[1])
        np.testing.assert_array_equal(frames[0], frames[2])

    def test_reused_track_frame_id_replaces_geometry_and_dead_tracks_are_released(self):
        renderer = forecast.ForecastRenderer(np.eye(3))
        item = packet()
        first = np.zeros((100, 100, 3), dtype=np.uint8)
        second = first.copy()
        replacement = deepcopy(item)
        for prediction in replacement['predictions']:
            prediction['predicted_position'][0] += 20
        with patch.object(forecast, 'ground_to_pixels', wraps=forecast.ground_to_pixels) as project:
            renderer.draw(first, [item])
            renderer.draw(second, [replacement])
            self.assertEqual(project.call_count, 2)
        self.assertFalse(np.array_equal(first, second))
        renderer.draw(second, [])
        self.assertEqual(renderer._cache, {})

    def test_enabled_contours_retain_uncertainty_and_are_cached_without_mutation(self):
        item = packet()
        before = deepcopy(item)
        renderer = forecast.ForecastRenderer(np.eye(3), draw_uncertainty=True)
        images = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(2)]
        with patch.object(forecast, 'uncertainty_ellipse', wraps=forecast.uncertainty_ellipse) as ellipse:
            for image in images:
                counts = renderer.draw(image, [item])
                self.assertEqual(counts['ellipses'], 12)
            self.assertEqual(ellipse.call_count, 12)
        np.testing.assert_array_equal(*images)
        self.assertEqual(item, before)


if __name__ == '__main__':
    unittest.main()
