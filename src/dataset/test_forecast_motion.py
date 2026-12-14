"""Forecast-only recovery, box-shape rejection, covariance, and clock checks."""

from copy import deepcopy
import unittest

import numpy as np

from src.ekf import PedestrianEKF, TrackEKFs
from src.forecast_motion import damped_transition, prepare_forecast
from src.dataset.analyze_forecast_cases import score, categorize


class ForecastMotionTests(unittest.TestCase):
    @staticmethod
    def fixture(seconds=False):
        scale = .05 if seconds else 1.
        samples = [(i*scale, np.array([10-.1*i, 5.])) for i in range(9)]
        boxes = [(i*scale, np.array([100-4*i, 50-2*i, 20., 80.])) for i in range(9)]
        state = np.array([10.3, 5., .02/scale, 0., .03/scale])
        covariance = np.diag([.1, .2, .1/scale**2, .4, .05/scale**2])
        return state, covariance, samples, boxes, np.diag([.02, .03]), .01/scale, 8*scale

    def test_damped_turn_half_life_and_independent_numerical_jacobian(self):
        state = np.array([1., 2., .5, .2, .06])
        for dt, half_life in ((1., 6.), (.05, .25), (6., 6.)):
            result, jacobian = damped_transition(state, dt, half_life)
            self.assertAlmostEqual(result[4], state[4]*2**(-dt/half_life))
            expected_heading = state[3]+state[4]*half_life/np.log(2)*(1-2**(-dt/half_life))
            self.assertAlmostEqual(result[3], expected_heading)
            epsilon = 1e-6
            numerical = np.column_stack([
                (damped_transition(state+np.eye(5)[i]*epsilon, dt, half_life)[0]
                 - damped_transition(state-np.eye(5)[i]*epsilon, dt, half_life)[0])/(2*epsilon)
                for i in range(5)])
            np.testing.assert_allclose(jacobian, numerical, atol=1e-8)

    def test_recovery_changes_only_supported_axis_and_keeps_psd_uncertainty(self):
        args = self.fixture()
        before = deepcopy(args)
        state, covariance, info = prepare_forecast(*args)
        self.assertEqual(info["recovery_axes"], [0])
        self.assertEqual(info["reason"], "motion_recovery")
        np.testing.assert_allclose(state[:2], [9.2, 5.])
        velocity = state[2]*np.array([np.cos(state[3]), np.sin(state[3])])
        np.testing.assert_allclose(velocity, [-.1, 0], atol=1e-12)
        self.assertEqual(state[4], 0.)
        self.assertGreater(covariance[0, 0], 0.)
        self.assertGreater(covariance[4, 4], 0.)
        np.testing.assert_allclose(covariance, covariance.T)
        self.assertGreaterEqual(np.linalg.eigvalsh(covariance).min(), -1e-12)
        for index in (0, 1, 4): np.testing.assert_array_equal(args[index], before[index])
        for index in (2, 3):
            for (t, value), (old_t, old_value) in zip(args[index], before[index]):
                self.assertEqual(t, old_t)
                np.testing.assert_array_equal(value, old_value)

    def test_box_height_change_is_not_accepted_as_body_motion(self):
        args = list(self.fixture())
        args[3] = [(i, np.array([100., 50., 20., 80.+i])) for i in range(9)]
        state, covariance, info = prepare_forecast(*args)
        self.assertEqual(info["reason"], "box_shape_motion")
        self.assertEqual(info["recovery_axes"], [])
        np.testing.assert_array_equal(state, args[0])
        np.testing.assert_array_equal(covariance, args[1])

    def test_stationary_heading_sign_is_not_evidence_of_reverse_motion(self):
        args = list(self.fixture())
        args[0][2] = .001
        state, covariance, info = prepare_forecast(*args)
        self.assertEqual(info["reason"], "unobservable_current_motion")
        self.assertEqual(info["recovery_axes"], [])
        np.testing.assert_array_equal(state, args[0])
        np.testing.assert_array_equal(covariance, args[1])

    def test_healthy_speed_is_not_replaced_due_to_a_direction_disagreement(self):
        args = list(self.fixture())
        args[0][2] = .08
        state, covariance, info = prepare_forecast(*args)
        self.assertEqual(info["reason"], "not_stalled")
        self.assertEqual(info["recovery_axes"], [])
        np.testing.assert_array_equal(state, args[0])
        np.testing.assert_array_equal(covariance, args[1])

    def test_stale_gapped_or_missing_box_history_cannot_trigger_recovery(self):
        for change in ("stale", "gap", "missing", "unaligned"):
            args = list(self.fixture())
            if change == "stale": args[-1] += 1
            if change == "missing": args[3] = args[3][1:]
            if change == "unaligned": args[3][-1] = (9, args[3][-1][1])
            if change == "gap":
                times = [0, 1, 2, 3, 4, 20, 21, 22, 23]
                for index in (2, 3): args[index] = [(t, pair[1]) for t, pair in zip(times, args[index])]
                args[-1] = 23
            with self.subTest(change=change):
                state, covariance, info = prepare_forecast(*args)
                self.assertEqual(info["recovery_axes"], [])
                np.testing.assert_array_equal(state, args[0])
                np.testing.assert_array_equal(covariance, args[1])

    def test_disagreeing_motion_segments_do_not_trigger_recovery(self):
        args = list(self.fixture())
        positions = [10., 10.1, 10.2, 10.3, 10.4, 10., 9.6, 9.2, 8.8]
        args[2] = [(i, np.array([p, 5.])) for i, p in enumerate(positions)]
        _, _, info = prepare_forecast(*args)
        self.assertEqual(info["recovery_axes"], [])

    def test_forecast_modes_preserve_identical_live_updates_and_independent_history(self):
        managers = {mode: TrackEKFs([.02, .03], forecast_mode=mode, motion_reacquisition=False)
                    for mode in ("legacy", "damped", "adaptive")}
        for frame in range(35):
            row = dict(frame_idx=frame, track_id=1, ground_position=[10-.1*frame, 5],
                       bbox_tlwh=[100-4*frame, 50-2*frame, 20, 80])
            for manager in managers.values():
                manager.step(frame, [row], [1])
                manager.filters[1].predict_future()
            for mode in ("damped", "adaptive"):
                np.testing.assert_array_equal(managers[mode].filters[1].x, managers["legacy"].filters[1].x)
                np.testing.assert_array_equal(managers[mode].filters[1].P, managers["legacy"].filters[1].P)
        self.assertEqual(len(managers["adaptive"].filters[1].box_samples), 9)
        with self.assertRaises(ValueError): TrackEKFs([.02, .03], forecast_mode="unknown")

    def test_recovery_forecast_in_both_clocks_is_detached_and_has_psd_covariances(self):
        results = []
        for seconds in (False, True):
            args = self.fixture(seconds)
            ekf = PedestrianEKF([10, 5], 0, [.02, .03], forecast_mode="adaptive",
                                warmup_frames=1, warmup_seconds=0.,
                                **({"timestamp_s": 0.} if seconds else {}))
            for i in range(1, 9):
                ekf.predict_to(i, i*.05 if seconds else None)
                ekf.update(args[2][i][1], bbox_tlwh=args[3][i][1])
            ekf.samples.clear(); ekf.samples.extend(deepcopy(args[2]))
            ekf.box_samples.clear(); ekf.box_samples.extend(deepcopy(args[3]))
            ekf.x, ekf.P = args[0].copy(), args[1].copy()
            before_x, before_p = ekf.x.copy(), ekf.P.copy()
            before_q, before_r = ekf.Q.copy(), ekf.R.copy()
            future = ekf.predict_future_seconds(.6, .05) if seconds else ekf.predict_future()
            self.assertTrue(all(p["recovery_axes"] == [0] for p in future))
            self.assertTrue(all(np.linalg.eigvalsh(p["predicted_covariance"]).min() >= -1e-10 for p in future))
            np.testing.assert_array_equal(ekf.x, before_x)
            np.testing.assert_array_equal(ekf.P, before_p)
            np.testing.assert_array_equal(ekf.Q, before_q)
            np.testing.assert_array_equal(ekf.R, before_r)
            results.append(future[-1]["predicted_position"])
        np.testing.assert_allclose(results, [[8., 5.], [8., 5.]], atol=1e-10)

    def test_metrics_use_all_offsets_and_case_groups_keep_worsened_windows(self):
        target = np.zeros((12, 2))
        predicted = target.copy(); predicted[:, 0] = np.arange(1, 13)
        self.assertEqual(score(predicted, target)["ade"], 6.5)
        self.assertEqual(score(predicted, target)["fde"], 12.)
        windows = []
        for before, after in ((1., .5), (.2, .3), (.4, .4)):
            windows.append({name: dict(ade=value, fde=value) for name, value in
                            (("legacy", before), ("adaptive", after), ("damped", before), ("linear", .6))})
        groups = categorize(windows)
        self.assertEqual(groups["improved_by_adaptive"]["adaptive"]["windows"], 1)
        self.assertEqual(groups["worsened_by_adaptive"]["adaptive"]["windows"], 1)
        self.assertEqual(groups["unchanged_by_adaptive"]["adaptive"]["windows"], 1)


if __name__ == "__main__":
    unittest.main()
