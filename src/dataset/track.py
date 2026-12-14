"""Track VIRAT pedestrians with YOLO26s and the original nwojke DeepSORT."""

import argparse
import sys
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo
from time import perf_counter

# Allow direct script execution as well as python -m from the repository root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))



ROOT = Path(__file__).resolve().parents[2]
import cv2
import numpy as np
import torch
from src.dataset.homography import ground_observations, load_virat_homography
from src.ekf import DEFAULT_Q, INITIALIZATION_OBSERVATIONS, TrackEKFs
from src.forecast_motion import forecast_configuration
from src.dataset.estimate_r import (TRACKER_MAX_AGE, YOLO_NMS_IOU, default_calibration_path,
                        configuration, load_gt, load_r_calibration, sha256)
from src.dataset.evaluate import QuantitativeEvaluation, FrameProcessingSpeed, group_id, save_json
from src.dataset.latency import PredictorLatency
from src.dataset.pipeline import OrderedDetectionStream
from src.dataset.forecast import (ForecastComparison, ForecastRenderer, GroundTruthAssociation, collect_forecasts,
                      draw_gt_paths, draw_trajectory_legend, draw_performance_metrics)


def run(args):
    from src.tracking_core import (YOLO, NearestNeighborDistanceMetric, Tracker,
                                  create_mars_encoder, draw_tracks, make_detections)
    for path in (args.source, args.model, args.mars_model):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output is None:
        timestamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%d_%H_%M")
        args.output = ROOT / "runs/tracking" / f"{args.source.stem}_{timestamp}.mp4"
    requested_output = args.output
    index = 2
    while args.output.exists():
        args.output = requested_output.with_name(
            f"{requested_output.stem}_{index}{requested_output.suffix}"
        )
        index += 1
    evaluation_output = args.evaluation_output or ROOT / "runs/evaluation" / f"{args.output.stem}.json"
    if args.evaluate and args.evaluation_output is None:
        requested_evaluation = evaluation_output
        evaluation_index = 2
        while evaluation_output.exists():
            evaluation_output = requested_evaluation.with_name(
                f"{requested_evaluation.stem}_{evaluation_index}{requested_evaluation.suffix}")
            evaluation_index += 1
    if args.evaluation_output is not None and not args.evaluate:
        raise ValueError("--evaluation-output requires --evaluate")
    if args.evaluate and evaluation_output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {evaluation_output}")

    methods = () if args.predictor == "none" else (args.predictor,)
    needs_ground = bool(methods or args.observations_output is not None)
    calibration_size = None
    if needs_ground:
        homography, calibration_size, homography_path = load_virat_homography(args.source)
        scene = homography_path.stem.split("_")[1]
        inverse_homography = np.linalg.inv(homography)
    latency = (PredictorLatency(methods, args.latency_warmup_frames)
               if args.measure_predictor_latency else None)
    comparisons = {name: ForecastComparison() for name in methods}
    renderers = {name: ForecastRenderer(inverse_homography, args.ellipse_points,
                                        args.forecast_line_thickness, args.draw_uncertainty)
                 for name in methods}
    managers = {}
    gt_association = GroundTruthAssociation()
    if args.forecast_line_thickness < 1:
        raise ValueError("Forecast line thickness must be positive")

    calibration = None
    calibration_path = None
    if "ekf" in methods:
        if args.ekf_r is not None:
            r = args.ekf_r
        else:
            calibration_path = args.r_calibration or default_calibration_path(
                args.source, args.model, args.imgsz
            )
            r, calibration = load_r_calibration(
                calibration_path, args.source, args.model, args.mars_model, args.imgsz
            )
        ekfs = TrackEKFs(r, q=args.ekf_q, p0=args.ekf_p0,
                         warmup_frames=args.ekf_warmup_frames, min_speed=args.ekf_min_speed,
                         initialization_image_size=calibration_size,
                         initialization_border_margin=args.ekf_init_border_margin,
                         forecast_mode=args.ekf_forecast_mode,
                         motion_reacquisition=args.ekf_motion_reacquisition)
        managers["ekf"] = ekfs
        settings = ekfs.options
        p0 = settings["p0"] if settings["p0"] is not None else [*r, 1.0, np.pi**2, 0.25]
    if "linear" in methods:
        from src.linear import TrackLinears
        managers["linear"] = TrackLinears(
            warmup_frames=args.ekf_warmup_frames, initialization_image_size=calibration_size,
            initialization_border_margin=args.ekf_init_border_margin)

    encoder, patch_shape = create_mars_encoder(args.mars_model)
    model = YOLO(str(args.model))
    metric = NearestNeighborDistanceMetric("cosine", 0.2, budget=None)
    tracker = Tracker(metric, max_iou_distance=0.7, max_age=TRACKER_MAX_AGE, n_init=3)
    capture = cv2.VideoCapture(str(args.source))
    writer = None
    observation_stream = None
    detection_stream = None
    frames = 0
    speed = FrameProcessingSpeed(warmup_frames=10)

    def synchronize_gpu():
        device = getattr(getattr(model, "predictor", None), "device", None)
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)

    def detect(frame):
        result = model.predict(source=frame, classes=[0], device=args.device,
                               imgsz=args.imgsz, iou=YOLO_NMS_IOU, save=False, verbose=False)[0]
        if args.pipeline_detection:
            # Publish completed CPU boxes; main-thread tracking never waits on
            # the next frame's CUDA work or touches mutable predictor state.
            result = result.cpu()
            synchronize_gpu()
        return result

    mode = f" + {args.predictor.upper()}" if methods else " (tracking only)"
    window = f"{args.model.stem} + Original DeepSORT{mode} (q / Esc: quit)"

    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {args.source}")
        gt_frames, gt_info = (load_gt(args.source, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
                              if needs_ground else ({}, None))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise RuntimeError("Video FPS is invalid")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        reference = None
        evaluation_schedule = None
        if args.evaluation_reference is not None:
            reference = json.loads(args.evaluation_reference.read_text())
            if (reference.get("predictor") != "ekf"
                    or reference["source_sha256"] != sha256(args.source)
                    or reference["annotation"]["sha256"] != gt_info["sha256"]
                    or reference["configuration"] != configuration(args.source, args.model, args.mars_model, args.imgsz)
                    or reference["initialization_policy"]["image_size"] != list(calibration_size)
                    or reference["initialization_policy"]["border_margin_pixels"] != args.ekf_init_border_margin
                    or reference["warmup_frames"] != args.ekf_warmup_frames):
                raise ValueError("Evaluation reference source/tracker/initialization differs")
            evaluation_schedule = {(w["start_frame_idx"], w["track_id"]) for w in reference["windows"]}
        evaluators = {name: QuantitativeEvaluation(
            gt_frames, homography, calibration_size, frame_count, method=name,
        ) for name in methods}
        if args.observations_output is not None:
            args.observations_output.parent.mkdir(parents=True, exist_ok=True)
            observation_stream = args.observations_output.open("x")
            metadata = dict(schema=1, type="deepsort_observations",
                            source=str(args.source.resolve()), source_sha256=sha256(args.source),
                            scene=scene, fps=fps, frame_count=frame_count,
                            homography_sha256=sha256(homography_path),
                            annotation_sha256=gt_info["sha256"],
                            configuration=configuration(args.source, args.model, args.mars_model, args.imgsz))
            observation_stream.write(json.dumps(metadata, allow_nan=False) + "\n")
        if args.pipeline_detection:
            detection_stream = OrderedDetectionStream(capture, detect)
        while True:
            if detection_stream is None:
                synchronize_gpu()
            frame_started = perf_counter()
            if detection_stream is None:
                ok, frame = capture.read()
            else:
                ok, frame, result = detection_stream.read()
            if not ok:
                if frames == 0:
                    raise RuntimeError(f"Cannot read first frame: {args.source}")
                break
            frame_size = (frame.shape[1], frame.shape[0])
            if calibration_size is not None and frame_size != calibration_size:
                raise ValueError(
                    f"Video size {frame_size} does not match calibration {calibration_size}; "
                    "use the corresponding original-resolution VIRAT video"
                )

            if detection_stream is None:
                result = detect(frame)
            detections = make_detections(frame, result, encoder, patch_shape)
            # Empty detections must still advance the original track lifecycle.
            tracker.predict()
            tracker.update(detections)
            observations = (ground_observations(tracker.tracks, homography, frames)
                            if needs_ground else [])
            active_ids = [track.track_id for track in tracker.tracks if track.is_confirmed()]
            states_by_method = {}
            forecasts_by_method = {}
            prediction_seconds = {}
            for method in methods:
                manager = managers[method]
                if latency is not None:
                    prediction_started = perf_counter()
                states_by_method[method] = manager.step(frames, observations, active_ids)
                if latency is not None:
                    # Include both state/history updates and future forecasting.
                    forecasts_by_method[method] = collect_forecasts(manager, tracker.tracks)
                    prediction_seconds[method] = perf_counter() - prediction_started
                state_lines = []
                for state in states_by_method[method] if args.log_state else ():
                    values = " ".join(
                        f"{name}={state[key]:.4f}" if state[key] is not None else f"{name}=--"
                        for name, key in (("px", "estimated_px"), ("py", "estimated_py"),
                                          ("v", "estimated_v"), ("theta", "estimated_theta"),
                                          ("omega", "estimated_omega")))
                    state_lines.append(f"STATE method={method} frame={frames} ID={state['track_id']} {values} "
                                       f"measured={state['has_measurement']}")
                if state_lines:
                    print("\n".join(state_lines), flush=True)
                if latency is None:
                    forecasts_by_method[method] = collect_forecasts(manager, tracker.tracks)
            if latency is not None:
                latency.record(frames, prediction_seconds,
                               {name: [p["track_id"] for p in packets]
                                for name, packets in forecasts_by_method.items()}, len(active_ids))
            gt_targets = gt_frames.get(frames, [])
            associations = (gt_association.step(frames, tracker.tracks, gt_targets, calibration_size)
                            if needs_ground else {})
            display_associations = (gt_association.for_display(tracker.tracks, gt_targets)
                                    if methods else {})
            if observation_stream is not None:
                observation_stream.write(json.dumps(dict(
                    frame_idx=frames, observations=observations, active_track_ids=active_ids,
                    associations=associations), allow_nan=False) + "\n")
            for method in methods:
                forecasts = forecasts_by_method[method]
                if evaluation_schedule is not None:
                    # Gate evaluation windows only, after native forecast timing.
                    forecasts = [p for p in forecasts if (frames, p["track_id"]) in evaluation_schedule]
                snapshots = comparisons[method].step(
                    frames, forecasts, gt_targets, associations, display_associations)
                evaluators[method].step(frames, snapshots, associations, observations,
                                        states_by_method[method], managers[method], forecasts)
                renderers[method].draw(frame, snapshots, label=method.upper())
            if methods:
                draw_gt_paths(frame, snapshots, args.forecast_line_thickness)
            draw_tracks(frame, tracker)
            if methods:
                draw_trajectory_legend(frame, args.predictor)
            else:
                cv2.putText(frame, "DeepSORT | tracking only", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            # Display the average through the previous completed frame.
            for method in methods:
                draw_performance_metrics(frame, evaluators[method].overlay_metrics(),
                                         speed.report()["processing_fps"], method=method)

            if writer is None and not args.no_save:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                    fps, (frame.shape[1], frame.shape[0]),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot write video: {args.output}")
            # Save the annotated frame, instead of YOLO's untracked output.
            if writer is not None:
                writer.write(frame)

            frames += 1
            quit_requested = False
            if not args.no_display:
                cv2.imshow(window, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    quit_requested = True
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    quit_requested = True
            if detection_stream is None:
                synchronize_gpu()
            speed.record(perf_counter() - frame_started)
            if quit_requested:
                break
            if args.max_frames is not None and frames >= args.max_frames:
                break
    finally:
        if detection_stream is not None:
            detection_stream.close()
        capture.release()
        if observation_stream is not None:
            observation_stream.close()
        if writer is not None:
            writer.release()
            print(f"Tracking video saved: {args.output.resolve()}", flush=True)
        if not args.no_display:
            cv2.destroyAllWindows()

    if args.evaluate:
        same_recording = (group_id(args.source) == group_id(calibration["source"])) if calibration else None
        metadata = {
            "source": str(args.source.resolve()), "scene": scene, "fps": fps,
            "predictor": args.predictor,
            "processing_speed": {
                **speed.report(),
                "scope": "frame read/detection wait through tracking, selected predictors, GT evaluation, overlays, logging and enabled IO; CUDA complete before handoff in pipeline mode, synchronized per iteration in serial mode; excludes model/GT loading and final resource release",
                "ordered_detection_pipeline": args.pipeline_detection,
                "display_enabled": not args.no_display,
                "video_save_enabled": not args.no_save,
                "state_logging_enabled": args.log_state,
                "uncertainty_overlay_enabled": args.draw_uncertainty,
                "forecast_geometry_cached": True,
                "device": str(getattr(getattr(model, "predictor", None), "device", args.device)),
                "imgsz": args.imgsz,
            },
            "source_sha256": sha256(args.source),
            "horizon_seconds": 12 / fps, "annotation": gt_info,
            "configuration": configuration(args.source, args.model, args.mars_model, args.imgsz),
        }
        if "ekf" in methods:
            metadata.update({
                "q_diagonal": list(args.ekf_q), "r_diagonal": list(map(float, r)),
                "p0_diagonal": list(map(float, p0)),
                "warmup_frames": args.ekf_warmup_frames, "min_speed": args.ekf_min_speed,
                "forecast_mode": args.ekf_forecast_mode,
                "forecast_policy": forecast_configuration(args.ekf_forecast_mode, args.ekf_motion_reacquisition),
                "motion_reacquisition": args.ekf_motion_reacquisition,
                "initialization_policy": {"image_size": list(calibration_size),
                                          "border_margin_pixels": args.ekf_init_border_margin,
                                          "max_accepted_frame_gap": ekfs.initialization_max_gap_frames,
                                          "observations": INITIALIZATION_OBSERVATIONS,
                                          "scope": "border/gap screening for initial bootstrap only"},
                "r_calibration": str(calibration_path) if calibration_path else None,
                "r_calibration_sha256": sha256(calibration_path) if calibration_path else None,
                "same_recording_as_r_calibration": same_recording,
                "evaluation_label": "development_same_R_recording" if same_recording else
                                    "provisional_R" if calibration is None else "unassigned_split",
            })
        if reference is not None:
            metadata["evaluation_reference"] = dict(path=str(args.evaluation_reference.resolve()),
                                                     sha256=sha256(args.evaluation_reference))
        if latency is not None:
            metadata["predictor_latency"] = latency.report({name: "cpu" for name in methods})
            metadata["predictor_latency"]["runtime"] = {
                "torch_version": str(torch.__version__), "numpy_version": np.__version__,
                "torch_num_threads": torch.get_num_threads(),
                "torch_num_interop_threads": torch.get_num_interop_threads(),
            }
        report = evaluators[methods[0]].report(metadata)
        save_json(evaluation_output, report)
        if latency is not None:
            print(json.dumps({"evaluation_output": str(evaluation_output),
                              "predictor_latency": report["predictor_latency"]["methods"]}), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Video path (VIRAT required for forecasting)")
    parser.add_argument("--model", type=Path, default=ROOT / "weights/yolo26s.pt")
    parser.add_argument(
        "--mars-model", type=Path, default=ROOT / "weights/mars-small128.pb"
    )
    parser.add_argument("--device", default="0", help="YOLO device (default: 0)")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO inference size (default: 960)")
    parser.add_argument(
        "--output", type=Path,
        help="MP4 path (default: runs/tracking/<source>_DD_HH_MM.mp4, Asia/Seoul); "
        "append a number if the path already exists",
    )
    parser.add_argument("--no-display", action="store_true", help="Run without a GUI")
    parser.add_argument("--no-save", action="store_true", help="Skip MP4 saving (e.g. batch evaluation)")
    parser.add_argument("--log-state", action=argparse.BooleanOptionalAction, default=True,
                        help="Print per-track EKF states; batched once per frame (default: enabled)")
    parser.add_argument("--draw-uncertainty", action="store_true",
                        help="Compute and draw covariance contours (default: trajectory only)")
    parser.add_argument("--pipeline-detection", action=argparse.BooleanOptionalAction, default=True,
                        help="Overlap next-frame detection and current CPU processing in order; no frame dropping")
    parser.add_argument("--predictor", choices=("ekf", "linear", "none"), default="ekf",
                        help="Trajectory predictor; none runs DeepSORT tracking only")
    parser.add_argument("--evaluation-reference", type=Path,
                        help="Linear evaluation: use start-frame/track windows from an EKF report")
    parser.add_argument("--observations-output", type=Path, help="Export DeepSORT coordinates/IDs to a new JSONL for offline analysis and predictor comparison")
    parser.add_argument("--max-frames", type=int, help="Stop after N processed frames (smoke runs/exports)")
    parser.add_argument("--measure-predictor-latency", action="store_true",
                        help="Time state/history update plus 12-frame forecasting separately per method; requires --evaluate")
    parser.add_argument("--latency-warmup-frames", type=int, default=50,
                        help="Exclude initial N video frames from prediction-only latency (default: 50)")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate fixed 12-frame predictions at a 13-frame start stride against original VIRAT GT")
    parser.add_argument("--evaluation-output", type=Path, help="Evaluation JSON path; requires --evaluate")
    noise = parser.add_mutually_exclusive_group()
    noise.add_argument("--r-calibration", type=Path, help="GT-derived R JSON (default: matching runs/calibration file)")
    noise.add_argument("--ekf-r", type=float, nargs=2, metavar=("VAR_X", "VAR_Y"),
                       help="Explicit provisional R variances; not GT-calibrated")
    parser.add_argument("--ekf-q", type=float, nargs=5, default=DEFAULT_Q,
                        metavar=("PX", "PY", "V", "THETA", "OMEGA"), help="Five Q diagonal variances per frame")
    parser.add_argument("--ekf-p0", type=float, nargs=5,
                        metavar=("PX", "PY", "V", "THETA", "OMEGA"), help="P0 variances (default: Rxx Ryy 1 pi^2 0.25)")
    parser.add_argument("--ekf-warmup-frames", type=int, default=9,
                        help="EKF/linear elapsed preparation frames after 9 observations; does not stop EKF estimation")
    parser.add_argument("--ekf-min-speed", type=float, default=0.01,
                        help="Stationary threshold in scene units/frame for initialization")
    parser.add_argument("--ekf-forecast-mode", choices=("legacy", "damped", "adaptive"), default="adaptive",
                        help="Future-only motion model; adaptive adds measured-motion recovery when box geometry is consistent")
    parser.add_argument("--ekf-motion-reacquisition", action=argparse.BooleanOptionalAction, default=True,
                        help="Repair a stalled recursive state after consistent measured motion; --no-ekf-motion-reacquisition restores the previous updates")
    parser.add_argument("--ekf-init-border-margin", type=float, default=1.0,
                        help="Exclude image-border boxes from initial EKF samples (pixels; default: 1)")
    parser.add_argument("--ellipse-points", type=int, choices=range(32, 65), default=48,
                        help="Samples per 95%% ground ellipse boundary (32..64; default: 48)")
    parser.add_argument("--forecast-line-thickness", type=int, default=1,
                        help="Forecast trajectory/ellipse line thickness in pixels (default: 1)")
    args = parser.parse_args(argv)
    if args.predictor == "none" and (args.evaluate or args.measure_predictor_latency):
        parser.error("--predictor none disables forecasting; prediction evaluation/latency is unavailable")
    if args.evaluation_reference is not None and (args.predictor != "linear" or not args.evaluate):
        parser.error("--evaluation-reference requires --predictor linear --evaluate")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.latency_warmup_frames < 0:
        parser.error("--latency-warmup-frames must be nonnegative")
    if args.measure_predictor_latency and not args.evaluate:
        parser.error("--measure-predictor-latency requires --evaluate")
    return args


if __name__ == "__main__":
    run(parse_args())
