"""Dataset pipeline evaluation, observation export and reference-cohort wiring."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from src.dataset import track


class TrackingPipelineTests(unittest.TestCase):
    def test_ekf_linear_evaluation_export_and_reference_cohort(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "VIRAT_S_010208_07_000768_000791.mp4"
            detector, mars = root / "yolo.pt", root / "mars.pb"
            for path in (source, detector, mars):
                path.touch()
            matrix_path = root / "VIRAT_0102_homography_img2world.txt"
            gt = {f: [(7, np.array([90 + f, 80, 20, 20.]))] for f in range(40)}

            class FakeTracker:
                def __init__(self, *args, **kwargs):
                    self.frame = -1
                    self.tracks = [SimpleNamespace(
                        track_id=1, is_confirmed=lambda: True, time_since_update=0,
                        to_tlwh=lambda: np.array([90 + self.frame, 80, 20, 20.]))]

                def predict(self):
                    pass

                def update(self, detections):
                    self.frame += 1

            detection_result = SimpleNamespace()
            detection_result.cpu = lambda: detection_result
            core = SimpleNamespace(
                YOLO=lambda _: SimpleNamespace(predict=lambda **kwargs: [detection_result],
                                              predictor=SimpleNamespace(device=torch.device("cpu"))),
                NearestNeighborDistanceMetric=lambda *args, **kwargs: None, Tracker=FakeTracker,
                create_mars_encoder=lambda _: (None, None), draw_tracks=lambda *args: None,
                make_detections=lambda *args: [])
            for method, pipelined in (("ekf", False), ("linear", False), ("ekf", True), ("linear", True)):
                with self.subTest(method=method, pipelined=pipelined):
                    tag = f"{method}_{pipelined}"
                    report_path, export_path = root / f"{tag}.json", root / f"{tag}.jsonl"
                    argv = [
                        "--source", str(source), "--model", str(detector), "--mars-model", str(mars),
                        "--no-display", "--no-save", "--device", "cpu", "--predictor", method,
                        "--ekf-r", "1", "1", "--evaluate", "--output", str(root / f"{tag}.mp4"),
                        "--evaluation-output", str(report_path), "--observations-output", str(export_path),
                        "--measure-predictor-latency", "--latency-warmup-frames", "5"]
                    argv += ["--pipeline-detection" if pipelined else "--no-pipeline-detection"]
                    if method == "linear":
                        argv += ["--evaluation-reference", str(root / f"ekf_{pipelined}.json")]
                    args = track.parse_args(argv)
                    camera = Mock()
                    camera.isOpened.return_value = True
                    camera.get.side_effect = lambda prop: 30 if prop == track.cv2.CAP_PROP_FPS else 40
                    camera.read.side_effect = [(True, np.zeros((300, 400, 3), dtype=np.uint8))
                                               for _ in range(40)] + [(False, None)]
                    with patch.dict("sys.modules", {"src.tracking_core": core}), \
                            patch.object(track.cv2, "VideoCapture", return_value=camera), \
                            patch.object(track, "load_virat_homography",
                                         return_value=(np.eye(3), (400, 300), matrix_path)), \
                            patch.object(track, "load_gt", return_value=(gt, {"sha256": "hash"})), \
                            patch.object(track, "configuration", return_value={}), \
                            patch.object(track, "load_r_calibration",
                                         side_effect=AssertionError("Unexpected R load")), \
                            patch.object(track, "sha256", return_value="hash"), \
                            redirect_stdout(io.StringIO()):
                        track.run(args)
                    report = json.loads(report_path.read_text())
                    self.assertGreater(report["evaluated_windows"], 0)
                    self.assertEqual(report["processing_speed"]["ordered_detection_pipeline"], pipelined)
                    if method == "ekf":
                        self.assertEqual(report["motion_reacquisition"], args.ekf_motion_reacquisition)
                        self.assertEqual(report["forecast_policy"]["motion_reacquisition"], args.ekf_motion_reacquisition)
                    latency = report["predictor_latency"]
                    self.assertEqual(latency["measured_frames"], 35)
                    self.assertEqual(latency["warmup_frames_excluded"], 5)
                    self.assertGreater(latency["matched_forecast_frames"], 0)
                    self.assertEqual(latency["methods"][method]["device"], "cpu")
                    if method == "linear":
                        reference = json.loads((root / f"ekf_{pipelined}.json").read_text())
                        keys = ("start_frame_idx", "track_id", "gt_id", "status")
                        self.assertEqual([[w[k] for k in keys] for w in report["windows"]],
                                         [[w[k] for k in keys] for w in reference["windows"]])
                        self.assertNotIn("r_diagonal", report)
                        self.assertEqual(report["ellipse_valid_points"], 0)
                        self.assertEqual(report["metrics"]["linear"], reference["metrics"]["linear"])
                    metadata, *rows = [json.loads(line) for line in export_path.read_text().splitlines()]
                    self.assertEqual(metadata["type"], "deepsort_observations")
                    self.assertEqual(len(rows), 40)
                    self.assertEqual(rows[-1]["observations"][0]["track_id"], 1)
                    camera.release.assert_called_once()

    def test_recursive_recovery_can_be_disabled_independently_of_forecast_model(self):
        self.assertTrue(track.parse_args(['--source', 'unused.mp4']).ekf_motion_reacquisition)
        self.assertTrue(track.parse_args(['--source', 'unused.mp4']).pipeline_detection)
        for enabled, option in ((True, '--ekf-motion-reacquisition'),
                                (False, '--no-ekf-motion-reacquisition')):
            args = track.parse_args(['--source', 'unused.mp4', option,
                                     '--ekf-forecast-mode', 'adaptive'])
            self.assertEqual(args.ekf_motion_reacquisition, enabled)
            self.assertEqual(args.ekf_forecast_mode, 'adaptive')


if __name__ == "__main__":
    unittest.main()
