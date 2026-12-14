"""Latency units, warmup and identical forecasting-workload selection."""

import unittest

from src.dataset.latency import PredictorLatency


class PredictorLatencyTests(unittest.TestCase):
    def test_paired_frames_require_the_same_nonempty_track_ids(self):
        timer = PredictorLatency(("ekf", "linear"), warmup_frames=1)
        timer.record(0, {"ekf": 1., "linear": 2.}, {"ekf": [1], "linear": [1]}, 1)
        timer.record(1, {"ekf": .001, "linear": .003}, {"ekf": [1], "linear": [2]}, 2)
        timer.record(2, {"ekf": .002, "linear": .004}, {"ekf": [2, 1], "linear": [1, 2]}, 2)
        timer.record(3, {"ekf": .004, "linear": .008}, {"ekf": [1], "linear": [1]}, 1)
        report = timer.report({"ekf": "cpu", "linear": "cpu"})
        self.assertEqual(report["measured_frames"], 3)
        self.assertEqual(report["matched_forecast_frames"], 2)
        ekf = report["methods"]["ekf"]["matched_forecast_frames"]
        self.assertAlmostEqual(ekf["mean_ms"], 3.)
        self.assertAlmostEqual(ekf["p95_ms"], 3.9)
        self.assertEqual(ekf["forecast_tracks"], 3)
        self.assertEqual(ekf["amortized_ms_per_forecast_track"], 2.)
        self.assertEqual(report["methods"]["linear"]["matched_forecast_frames"]["mean_ms"], 6.)

    def test_no_forecasts_or_unfinished_warmup_does_not_invent_zero_latency(self):
        timer = PredictorLatency(("ekf", "linear"), warmup_frames=1)
        timer.record(0, {"ekf": .1, "linear": .2}, {"ekf": [], "linear": []}, 0)
        report = timer.report({"ekf": "cpu", "linear": "cpu"})
        self.assertEqual(report["measured_frames"], 0)
        self.assertIsNone(report["methods"]["ekf"]["all_frames"]["mean_ms"])
        timer.record(1, {"ekf": .1, "linear": .2}, {"ekf": [], "linear": []}, 0)
        report = timer.report({"ekf": "cpu", "linear": "cpu"})
        self.assertEqual(report["measured_frames"], 1)
        self.assertEqual(report["matched_forecast_frames"], 0)
        self.assertIsNone(report["methods"]["linear"]["matched_forecast_frames"]["mean_ms"])

    def test_incomplete_methods_and_invalid_durations_are_rejected(self):
        timer = PredictorLatency(("ekf", "linear"))
        for seconds in ({"ekf": .1}, {"ekf": 0, "linear": .1},
                        {"ekf": float("nan"), "linear": .1}):
            with self.assertRaises(ValueError):
                timer.record(0, seconds, {"ekf": [1], "linear": [1]}, 1)
        with self.assertRaises(ValueError):
            timer.record(1, {"ekf": .1, "linear": .1}, {"ekf": [1], "linear": [1]}, 1)


if __name__ == "__main__":
    unittest.main()
