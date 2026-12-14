"""Replay fixed GT windows, compare forecast modes, and retain good/bad cases."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ekf import TrackEKFs
from src.dataset.estimate_r import load_gt
from src.dataset.homography import load_virat_homography, pixel_to_ground


MODES = ("legacy", "damped", "adaptive")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score(prediction, target):
    errors = np.linalg.norm(np.asarray(prediction)-np.asarray(target), axis=1)
    if errors.shape != (12,) or not np.isfinite(errors).all():
        raise ValueError("Expected twelve finite future position errors")
    return dict(ade=float(errors.mean()), fde=float(errors[-1]), errors_by_offset=errors.tolist())


def mean_metrics(windows, method):
    return dict(windows=len(windows), **{
        metric: float(np.mean([w[method][metric] for w in windows])) if windows else None
        for metric in ("ade", "fde")})


def categorize(windows):
    groups = {
        "baseline_better_or_equal_to_linear": [w for w in windows if w["legacy"]["ade"] <= w["linear"]["ade"]],
        "baseline_worse_than_linear": [w for w in windows if w["legacy"]["ade"] > w["linear"]["ade"]],
        "improved_by_adaptive": [w for w in windows if w["adaptive"]["ade"] < w["legacy"]["ade"]-1e-9],
        "worsened_by_adaptive": [w for w in windows if w["adaptive"]["ade"] > w["legacy"]["ade"]+1e-9],
        "unchanged_by_adaptive": [w for w in windows if abs(w["adaptive"]["ade"]-w["legacy"]["ade"]) <= 1e-9],
    }
    return {name: {method: mean_metrics(items, method) for method in (*MODES, "linear")}
            for name, items in groups.items()}


def replay(reference_path, baseline_factory):
    reference_path = Path(reference_path)
    report = json.loads(reference_path.read_text())
    observations_path = reference_path.with_suffix(".jsonl")
    if (not report["complete_video"] or report["horizon_frames"] != 12
            or report.get("forecast_mode", "legacy") != "legacy"):
        raise ValueError("Need a complete original-EKF report and its observation stream")
    policy = report["initialization_policy"]
    options = dict(r=report["r_diagonal"], q=report["q_diagonal"], p0=report["p0_diagonal"],
                   warmup_frames=report["warmup_frames"], min_speed=report["min_speed"],
                   initialization_image_size=policy["image_size"],
                   initialization_border_margin=policy["border_margin_pixels"],
                   initialization_max_gap_frames=policy["max_accepted_frame_gap"])
    managers = {name: TrackEKFs(**options, forecast_mode=name, motion_reacquisition=False) for name in MODES}
    baseline = baseline_factory(**options)
    gt, gt_info = load_gt(Path(report["source"]), report["processed_frames"])
    matrix, _, matrix_path = load_virat_homography(report["source"])
    if gt_info["sha256"] != report["annotation"]["sha256"]:
        raise ValueError("Original annotation changed")
    schedule = defaultdict(list)
    for window in report["windows"]:
        schedule[window["start_frame_idx"]].append(window)
    windows, last_seen = [], {}
    available, live, reasons = Counter(), Counter(), Counter()
    max_difference = 0.
    with observations_path.open() as stream:
        header = json.loads(next(stream))
        if (header["type"] != "deepsort_observations"
                or header["configuration"] != report["configuration"]
                or header["source_sha256"] != report["source_sha256"]
                or header["annotation_sha256"] != gt_info["sha256"]
                or header["homography_sha256"] != sha256(matrix_path)):
            raise ValueError("Observation, reference, and GT provenance differ")
        frames = 0
        for row in map(json.loads, stream):
            frame = row["frame_idx"]
            if frame != frames:
                raise ValueError("Expected consecutive frames beginning at zero")
            frames += 1
            active = row["active_track_ids"]
            last_seen = {tid: time for tid, time in last_seen.items() if tid in active}
            last_seen.update({o["track_id"]: frame for o in row["observations"]})
            baseline.step(frame, row["observations"], active)
            for name, manager in managers.items():
                manager.step(frame, row["observations"], active)
                if set(manager.filters) != set(baseline.filters):
                    raise ValueError("Track lifecycle differs")
                for tid, ekf in manager.filters.items():
                    original = baseline.filters[tid]
                    if (not np.array_equal(ekf.x, original.x) or not np.array_equal(ekf.P, original.P)
                            or ekf.forecast_ready() != original.forecast_ready()):
                        raise ValueError("Forecast change affected recursive state, covariance, or readiness")
                    live[name] += int(ekf.forecast_ready() and frame-last_seen.get(tid, -100) <= 1)
            for window in schedule.get(frame, []):
                tid = window["track_id"]
                if row["associations"].get(str(tid)) != window["gt_id"]:
                    raise ValueError("Locked GT association differs")
                forecasts = {}
                for name, manager in managers.items():
                    ekf = manager.filters.get(tid)
                    predicted = ekf.predict_future() if ekf is not None else []
                    if predicted:
                        available[name] += 1
                        forecasts[name] = predicted
                if window["status"] != "evaluated":
                    continue
                if set(forecasts) != set(MODES):
                    raise ValueError("Lost a scored forecast; refusing to exclude it")
                frozen_prediction = baseline.filters[tid].predict_future()
                frozen_points = np.array([p["predicted_position"] for p in frozen_prediction])
                difference = float(np.max(np.abs(frozen_points-np.array(window["predicted_ground"]))))
                max_difference = max(max_difference, difference)
                if difference > 1e-10:
                    raise ValueError("Frozen pre-change EKF does not reproduce saved forecasts")
                item = {k: window[k] for k in ("start_frame_idx", "end_frame_idx", "track_id", "gt_id")}
                item.update(source=report["source"], scene=report["scene"], seconds=frame/report["fps"],
                            gt_future=window["gt_ground"], linear_predictions=window["linear_ground"])
                ekf = managers["adaptive"].filters[tid]
                state, covariance, context = ekf.forecast_initial_state()
                item.update(state=ekf.x.tolist(), forecast_state=state.tolist(), context=context,
                            history=[dict(time=t, position=z.tolist()) for t, z in ekf.samples],
                            box_history=[dict(time=t, box=b.tolist()) for t, b in ekf.box_samples],
                            observation=next((o for o in row["observations"] if o["track_id"] == tid), None))
                current_box = dict(gt.get(frame, [])).get(window["gt_id"])
                if current_box is not None:
                    x, y, width, height = current_box
                    current_gt = np.array(pixel_to_ground((x+width/2, y+height), matrix))
                    displacement = np.array(window["gt_ground"])[-1]-current_gt
                    gt_velocity = displacement/12
                    velocity = ekf.x[2]*np.array([np.cos(ekf.x[3]), np.sin(ekf.x[3])])
                    item.update(gt_box=current_box.tolist(), gt_current=current_gt.tolist(),
                                current_position_error=float(np.linalg.norm(ekf.x[:2]-current_gt)),
                                gt_average_velocity=gt_velocity.tolist(), estimated_velocity=velocity.tolist())
                    for key, point in (("forecast_origin_error", state[:2]),
                                       ("observation_position_error", item["observation"]["ground_position"] if item["observation"] else None)):
                        item[key] = float(np.linalg.norm(np.asarray(point)-current_gt)) if point is not None else None
                reasons[context["reason"]] += 1
                for name, predicted in forecasts.items():
                    points = [p["predicted_position"] for p in predicted]
                    item[name] = score(points, window["gt_ground"])
                    item[name]["predictions"] = points
                    item[name]["position_covariances"] = [np.asarray(p["predicted_covariance"])[:2, :2].tolist() for p in predicted]
                item["linear"] = score(window["linear_ground"], window["gt_ground"])
                item["ade_change"] = item["adaptive"]["ade"]-item["legacy"]["ade"]
                item["fde_change"] = item["adaptive"]["fde"]-item["legacy"]["fde"]
                windows.append(item)
    if (frames != header["frame_count"] or frames != report["processed_frames"]
            or len(windows) != report["evaluated_windows"]):
        raise ValueError("Incomplete replay")
    if len(set(available.values())) != 1 or available["legacy"] != len(report["windows"]):
        raise ValueError("Forecast availability differs")
    if len(set(live.values())) != 1 or live["legacy"] != report["live_forecast_track_frames"]:
        raise ValueError("Native forecast workload differs")
    return dict(source=report["source"], source_sha256=report["source_sha256"], scene=report["scene"],
                reference=str(reference_path.resolve()), reference_sha256=sha256(reference_path),
                observations=str(observations_path.resolve()), observations_sha256=sha256(observations_path),
                q_diagonal=report["q_diagonal"], r_diagonal=report["r_diagonal"], p0_diagonal=report["p0_diagonal"],
                initialization_policy=policy, processed_frames=frames, horizon_seconds=report["horizon_seconds"],
                methods={name: mean_metrics(windows, name) for name in (*MODES, "linear")},
                available_windows=dict(available), forecast_track_frames=dict(live),
                reasons=dict(reasons), baseline_max_prediction_difference=max_difference, windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", choices=("development", "confirmation"), required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("prechange_ekf", args.baseline_source)
    baseline_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline_module)
    clips = [replay(path, baseline_module.TrackEKFs) for path in args.reference]
    if len({c["scene"] for c in clips}) != 1 or len({c["source_sha256"] for c in clips}) != len(clips):
        raise ValueError("Do not pool scenes or duplicate clips")
    windows = [w for clip in clips for w in clip["windows"]]
    methods = {name: mean_metrics(windows, name) for name in (*MODES, "linear")}
    summary = dict(schema=1, label=args.label, clips=len(clips), scene=clips[0]["scene"],
                   horizon_frames=12, horizon_seconds=clips[0]["horizon_seconds"], units="scene units; not confirmed metres",
                   evaluated_windows=len(windows), methods=methods, groups=categorize(windows),
                   improvement_percent={name: {m:100*(1-methods[name][m]/methods["legacy"][m]) for m in ("ade", "fde")} for name in ("damped", "adaptive")},
                   baseline_sha256=sha256(args.baseline_source),
                   implementation_sha256={name:sha256(Path(__file__).resolve().parents[1]/name) for name in ("ekf.py", "forecast_motion.py")},
                   protocol="Full identical input replay; fixed pre-change windows/GT; GT only in scoring/diagnosis; all recursive states and covariances verified identical to frozen baseline at every frame; no error trimming",
                   per_clip=[{k:v for k,v in clip.items() if k != "windows"} for clip in clips])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, data in (("summary.json", summary), ("windows.json", windows)):
        (args.output_dir/name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    columns = ["source", "start_frame_idx", "seconds", "track_id", "gt_id", "reason", "recovery_axes", "ade_change", "fde_change"]
    columns += [f"{method}_{metric}" for method in (*MODES, "linear") for metric in ("ade", "fde")]
    with (args.output_dir/"windows.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for window in windows:
            row = {key:window[key] for key in columns if key in window}
            row.update(reason=window["context"]["reason"], recovery_axes=str(window["context"]["recovery_axes"]))
            row.update({f"{method}_{metric}":window[method][metric] for method in (*MODES, "linear") for metric in ("ade", "fde")})
            writer.writerow(row)
    print(json.dumps({k:summary[k] for k in ("label", "evaluated_windows", "methods", "improvement_percent", "groups")}, indent=2))
    print(f"Saved: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
