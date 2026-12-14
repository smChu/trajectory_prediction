"""Regression checks for recursive recovery from a falsely stationary EKF."""

import unittest

import numpy as np

from src.ekf import PedestrianEKF
from src.forecast_motion import prepare_forecast, REACQUISITION_CONFIRMATIONS
from src.dataset import test_forecast_motion as fixtures


class MotionReacquisitionTests(unittest.TestCase):
    def test_zero_speed_recovers_independently_of_placeholder_heading(self):
        for seconds in (False, True):
            for heading in (0., np.pi/2, -np.pi):
                args = list(fixtures.ForecastMotionTests.fixture(seconds))
                args[0][2:4] = [0., heading]
                state, covariance, context = prepare_forecast(*args, reacquire=True)
                self.assertEqual(context['reason'], 'motion_reacquisition')
                self.assertEqual(context['recovery_axes'], [0])
                self.assertLess(state[2]*np.cos(state[3]), 0.)
                self.assertGreater(covariance[3, 3], 0.)
                self.assertGreater(covariance[4, 4], 0.)
                self.assertGreaterEqual(np.linalg.eigvalsh(covariance).min(), -1e-12)

    def test_same_direction_severe_underspeed_is_recovered(self):
        args = list(fixtures.ForecastMotionTests.fixture())
        args[0][3] = np.pi
        state, _, context = prepare_forecast(*args, reacquire=True)
        self.assertEqual(context['recovery_axes'], [0])
        self.assertAlmostEqual(state[2], .1)

    def test_moderate_underspeed_and_stationary_noise_are_not_reinitialized(self):
        args = list(fixtures.ForecastMotionTests.fixture())
        args[0][2:4] = [.03, np.pi]
        state, covariance, context = prepare_forecast(*args, reacquire=True)
        self.assertEqual(context['reason'], 'not_stalled')
        np.testing.assert_array_equal(state, args[0])
        np.testing.assert_array_equal(covariance, args[1])
        args[0][2] = 0.
        args[2] = [(t, np.array([10.+.001*(-1)**t, 5.])) for t in range(9)]
        _, _, context = prepare_forecast(*args, reacquire=True)
        self.assertEqual(context['recovery_axes'], [])

    def test_noise_scale_and_box_height_guard_reject_false_movement(self):
        args = list(fixtures.ForecastMotionTests.fixture())
        args[0][2] = 0.
        args[2] = [(t, np.array([10.-.01*t, 5.])) for t in range(9)]
        _, _, context = prepare_forecast(*args, reacquire=True)
        self.assertEqual(context['recovery_axes'], [])
        args = list(fixtures.ForecastMotionTests.fixture())
        args[0][2] = 0.
        args[3] = [(i, np.array([100., 50., 20., 80.+i])) for i in range(9)]
        _, _, context = prepare_forecast(*args, reacquire=True)
        self.assertEqual(context['reason'], 'box_shape_motion')
        self.assertEqual(context['recovery_axes'], [])

    @staticmethod
    def stalled_filter(enabled=True):
        ekf = PedestrianEKF([10., 5.], 0, [.02, .03], q=[0.]*5,
                            bbox_tlwh=[100., 50., 20., 80.],
                            motion_reacquisition=enabled, warmup_frames=1)
        for frame in range(1, 9):
            ekf.predict_to(frame)
            ekf.update([10.-.1*frame, 5.], [100.-4*frame, 50.-2*frame, 20., 80.])
        # Reproduce an overconfident, nearly stationary posterior despite motion.
        ekf.x = np.array([11., 5., .001, 1., .02])
        ekf.P = np.eye(5)*1e-8
        return ekf

    @staticmethod
    def observe(ekf, frame, box=True):
        ekf.predict_to(frame)
        ekf.update([10.-.1*frame, 5.],
                   [100.-4*frame, 50.-2*frame, 20., 80.] if box else None)

    def test_only_consecutive_confirmed_updates_repair_the_recursive_state(self):
        ekf = self.stalled_filter()
        for frame in range(9, 9+REACQUISITION_CONFIRMATIONS-1):
            self.observe(ekf, frame)
            self.assertEqual(ekf.motion_reacquisition_count, 0)
        self.observe(ekf, 9+REACQUISITION_CONFIRMATIONS-1)
        self.assertEqual(ekf.motion_reacquisition_count, 1)
        self.assertAlmostEqual(ekf.x[2], .1, places=5)
        self.assertAlmostEqual(ekf.x[0], 8.9, places=5)
        self.assertGreater(ekf.P[3, 3], 0.)
        state, covariance = ekf.x.copy(), ekf.P.copy()
        original_q, original_r, original_p0 = ekf.Q.copy(), ekf.R.copy(), ekf.P0.copy()
        ekf.predict_future()
        ekf.predict_future()
        np.testing.assert_array_equal(ekf.x, state)
        np.testing.assert_array_equal(ekf.P, covariance)
        self.assertEqual(ekf.motion_reacquisition_count, 1)
        np.testing.assert_array_equal(ekf.Q, original_q)
        np.testing.assert_array_equal(ekf.R, original_r)
        np.testing.assert_array_equal(ekf.P0, original_p0)
        self.observe(ekf, 12)
        self.assertLess(ekf.x[0], state[0])
        self.assertEqual(ekf.motion_reacquisition_count, 1)

    def test_missing_measurement_or_box_breaks_confirmation(self):
        for missing in ('measurement', 'box'):
            ekf = self.stalled_filter()
            self.observe(ekf, 9)
            if missing == 'box':
                self.observe(ekf, 10, box=False)
            self.observe(ekf, 11)
            self.observe(ekf, 12)
            self.assertEqual(ekf.motion_reacquisition_count, 0)

    def test_disabled_recovery_does_not_reset_a_stalled_filter(self):
        ekf = self.stalled_filter(enabled=False)
        for frame in range(9, 14):
            self.observe(ekf, frame)
        self.assertEqual(ekf.motion_reacquisition_count, 0)
        self.assertLess(ekf.x[2], .01)


if __name__ == '__main__':
    unittest.main()
