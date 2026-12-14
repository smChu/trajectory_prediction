"""Known linear forecasts, cohort matching, latency pooling and MR boundaries."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from src.linear import TrackLinears, linear_forecast
from src.ekf import TrackEKFs
from src.dataset.benchmark_linear_ekf import observation_digest, summarize_comparison


class LinearTests(unittest.TestCase):
    @staticmethod
    def observation(frame, tid=1, border=False):
        return dict(frame_idx=frame, track_id=tid, ground_position=[frame*.1+tid, frame*.02],
                    bbox_tlwh=[0 if border else 30, 40, 20, 40])

    def test_irregular_times_future_frame_anchor_and_no_mutation(self):
        samples = [(frame, np.array([2+3*frame, -1+2*frame]))
                   for frame in (0, 1, 2, 4, 5, 6, 8, 9, 11)]
        before = deepcopy(samples)
        prediction = linear_forecast(samples, 13)  # two frames without measurements
        expected = np.array([[2+3*t, -1+2*t] for t in range(14, 26)])
        np.testing.assert_allclose(prediction, expected, atol=1e-12)
        for left, right in zip(samples, before):
            np.testing.assert_array_equal(left[1], right[1])

    def test_border_gap_warmup_and_deleted_id_match_reference_history(self):
        managers = [TrackEKFs([.02, .03], initialization_image_size=(320,240)),
                    TrackLinears(initialization_image_size=(320,240))]
        for frame in range(35):
            observations = [] if frame in (3,4,5,6,20) else [self.observation(frame, border=frame < 2)]
            for manager in managers:
                manager.step(frame, observations, [1])
            self.assertEqual(set(managers[0].filters), set(managers[1].filters))
            if not managers[0].filters:
                continue
            a,b = [m.filters[1] for m in managers]
            self.assertEqual([f for f,_ in a.samples], [f for f,_ in b.samples])
            self.assertEqual(a.forecast_ready(), b.forecast_ready())
            if b.forecast_ready():
                expected = linear_forecast(a.samples, frame)
                np.testing.assert_allclose([p['predicted_position'] for p in b.predict_future()], expected)
                self.assertNotIn('predicted_covariance', b.predict_future()[0])
        for manager in managers:
            manager.step(35, [], [])
            self.assertEqual(manager.filters, {})
            manager.step(36, [self.observation(36)], [1])
            self.assertEqual(len(manager.filters[1].samples), 1)


class ComparisonTests(unittest.TestCase):
    @staticmethod
    def pair():
        pair = {}
        for name, errors in (('ekf', [1.,2.]), ('linear', [.5,1.])):
            windows = []
            for tid, error in enumerate(errors, 1):
                windows.append(dict(start_frame_idx=16, end_frame_idx=28, track_id=tid, gt_id=tid,
                                    status='evaluated', gt_ground=np.zeros((12,2)).tolist(),
                                    predicted_ground=np.zeros((12,2)).tolist(),
                                    linear_ground=np.zeros((12,2)).tolist(),
                                    **{name:dict(ade=error/2, fde=error)}))
            samples = [dict(frame_idx=frame, active_tracks=2, forecast_ids={name:ids},
                            elapsed_ms={name:ms}) for frame, ids, ms in
                       ((50,[1,2],1.), (51,[1,2],3.), (52,[1,2] if name=='ekf' else [1],999.))]
            pair[name] = dict(source='test.mp4', source_sha256='hash', complete_video=True,
                              configuration={}, processed_frames=110, horizon_frames=12, horizon_seconds=.5,
                              windows=windows, predictor_latency=dict(samples=samples),
                              processing_speed=dict(measured_frames=100, elapsed_seconds=10.,
                                                    processing_fps=10., scope='full pipeline'))
        return pair

    def test_six_metrics_strict_miss_boundary_weighted_fps_and_equal_id_latency(self):
        first, second = self.pair(), self.pair()
        for report in second.values():
            report['processing_speed'].update(elapsed_seconds=5., processing_fps=20.)
        summary = summarize_comparison([first,second], 1.)
        ekf,linear = summary['methods']['ekf'], summary['methods']['linear']
        self.assertEqual(ekf['ade'], .75)
        self.assertEqual(ekf['fde'], 1.5)
        self.assertEqual(ekf['miss_rate_percent'], 50.)
        self.assertEqual(linear['miss_rate_percent'], 0.)
        self.assertAlmostEqual(ekf['processing_fps'], 200/15)
        self.assertEqual(ekf['mean_prediction_ms'], 2.)
        self.assertEqual(ekf['p95_prediction_ms'], 3.)
        self.assertEqual(ekf['evaluated_windows'], 2)
        self.assertEqual(ekf['prediction_timing_samples'], 4)
        self.assertEqual(summary['matched_latency_frames_per_repeat'], [2,2])

    def test_mismatch_or_missing_results_rejected_instead_of_fabricated_scores(self):
        for change in ('cohort', 'prediction', 'no_latency', 'no_gt', 'partial'):
            pair = self.pair()
            if change == 'cohort': pair['linear']['windows'][0]['track_id'] = 9
            if change == 'prediction': pair['linear']['windows'][0]['predicted_ground'][0][0] = 3.
            if change == 'no_latency': pair['linear']['predictor_latency']['samples'] = []
            if change == 'no_gt':
                for report in pair.values():
                    for window in report['windows']: window['status'] = 'unmatched_at_start'
            if change == 'partial': pair['ekf']['complete_video'] = False
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize_comparison([pair], 1.)
        for threshold in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError): summarize_comparison([self.pair()], threshold)

    def test_input_digest_detects_position_and_identity_changes(self):
        with TemporaryDirectory() as folder:
            a,b = [Path(folder)/name for name in ('a.jsonl','b.jsonl')]
            header = dict(type='deepsort_observations')
            row = dict(frame_idx=0, observations=[dict(track_id=1,ground_position=[1.,2.])],
                       active_track_ids=[1], associations={'1':7})
            dump = lambda p,r:p.write_text(json.dumps(header)+'\n'+json.dumps(r)+'\n')
            dump(a,row); dump(b,row)
            self.assertEqual(observation_digest(a), observation_digest(b))
            row['observations'][0]['ground_position'][0] += .1
            dump(b,row)
            self.assertNotEqual(observation_digest(a), observation_digest(b))


if __name__ == '__main__':
    unittest.main()
