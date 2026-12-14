"""Compare recursive motion recovery against a frozen predictor on fixed inputs."""

import argparse
from collections import Counter, defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from src.ekf import TrackEKFs
from src.dataset.analyze_forecast_cases import score, sha256


def frozen_factory(snapshot):
    """Load both pre-change modules; do not mix a frozen EKF with new helpers."""
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    import src.forecast_motion as motion
    frozen_motion = load("reacquisition_baseline_motion", snapshot/"forecast_motion.py")
    try:
        sys.modules["src.forecast_motion"] = frozen_motion
        module = load("reacquisition_baseline_ekf", snapshot/"ekf.py")
    finally:
        sys.modules["src.forecast_motion"] = motion
    return module.TrackEKFs


def metrics(windows, method):
    return {metric: float(np.mean([w[method][metric] for w in windows])) if windows else None
            for metric in ("ade", "fde")}


def write_windows_csv(path, windows):
    columns = ["source", "start_frame_idx", "end_frame_idx", "track_id", "gt_id",
               "ade_change", "fde_change", "last_reacquisition_frame"]
    columns += [f"{method}_{metric}" for method in ("before", "after", "linear") for metric in ("ade", "fde")]
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        for window in windows:
            row = {key:window[key] for key in columns if key in window}
            event = window["last_motion_reacquisition"]
            row["last_reacquisition_frame"] = event["frame_idx"] if event else None
            row.update({f"{method}_{metric}":window[method][metric]
                        for method in ("before", "after", "linear") for metric in ("ade", "fde")})
            writer.writerow(row)


def replay(reference, baseline_factory):
    report = json.loads(reference.read_text())
    if not report["complete_video"] or report["horizon_frames"] != 12:
        raise ValueError("Need a complete twelve-frame reference")
    policy = report["initialization_policy"]
    options = dict(r=report["r_diagonal"], q=report["q_diagonal"], p0=report["p0_diagonal"],
                   warmup_frames=report["warmup_frames"], min_speed=report["min_speed"],
                   initialization_image_size=policy["image_size"],
                   initialization_border_margin=policy["border_margin_pixels"],
                   initialization_max_gap_frames=policy["max_accepted_frame_gap"])
    before = baseline_factory(**options, forecast_mode="adaptive")
    after = TrackEKFs(**options, forecast_mode="adaptive", motion_reacquisition=True)
    unchanged = TrackEKFs(**options, forecast_mode="adaptive", motion_reacquisition=False)
    reference_manager = (before if report.get("forecast_mode", "legacy") == "adaptive"
                         else baseline_factory(**options, forecast_mode=report.get("forecast_mode", "legacy")))
    schedule = defaultdict(list)
    for window in report["windows"]:
        schedule[window["start_frame_idx"]].append(window)
    windows, events = [], []
    frames, available, max_difference = 0, Counter(), 0.
    with reference.with_suffix(".jsonl").open() as stream:
        header = json.loads(next(stream))
        for key, expected in (("type", "deepsort_observations"), ("configuration", report["configuration"]),
                              ("source_sha256", report["source_sha256"]),
                              ("annotation_sha256", report["annotation"]["sha256"])):
            if header[key] != expected:
                raise ValueError(f"Reference/input provenance mismatch: {key}")
        for row in map(json.loads, stream):
            frame = row["frame_idx"]
            if frame != frames:
                raise ValueError("Missing or repeated input frame")
            frames += 1
            previous_counts = {tid: ekf.motion_reacquisition_count for tid, ekf in after.filters.items()}
            for manager in (before, after, unchanged):
                manager.step(frame, row["observations"], row["active_track_ids"])
            if reference_manager is not before:
                reference_manager.step(frame, row["observations"], row["active_track_ids"])
            if set(before.filters) != set(after.filters) or set(before.filters) != set(unchanged.filters):
                raise ValueError("Track lifecycle changed")
            for tid, ekf in unchanged.filters.items():
                original = before.filters[tid]
                if not np.array_equal(ekf.x, original.x) or not np.array_equal(ekf.P, original.P):
                    raise ValueError("Disabling reacquisition must reproduce the frozen baseline exactly")
                candidate = after.filters[tid]
                if candidate.forecast_ready() != original.forecast_ready():
                    raise ValueError("Forecast readiness changed")
                if candidate.motion_reacquisition_count > previous_counts.get(tid, 0):
                    events.append(dict(track_id=tid, **candidate.last_motion_reacquisition,
                                       before_state=original.x.tolist(), after_state=candidate.x.tolist()))
            for window in schedule.get(frame, []):
                tid = window["track_id"]
                if row["associations"].get(str(tid)) != window.get("gt_id"):
                    raise ValueError("Reference GT association changed")
                forecasts = {name: manager.filters[tid].predict_future()
                             for name, manager in (("before", before), ("after", after))}
                for name, prediction in forecasts.items():
                    available[name] += bool(prediction)
                if window["status"] != "evaluated":
                    continue
                if any(len(prediction) != 12 for prediction in forecasts.values()):
                    raise ValueError("Lost a scored window; refusing to exclude it")
                saved = reference_manager.filters[tid].predict_future()
                difference = float(np.max(np.abs(np.array([p["predicted_position"] for p in saved])
                                                      - np.array(window["predicted_ground"]))))
                max_difference = max(max_difference, difference)
                if difference > 1e-10:
                    raise ValueError("Frozen predictor does not reproduce reference predictions")
                item = {k: window[k] for k in ("start_frame_idx", "end_frame_idx", "track_id", "gt_id")}
                item.update(source=report["source"], before_state=before.filters[tid].x.tolist(),
                            after_state=after.filters[tid].x.tolist(),
                            last_motion_reacquisition=after.filters[tid].last_motion_reacquisition)
                # All forecasts above use only past observations. GT enters here.
                for name, prediction in forecasts.items():
                    points = [p["predicted_position"] for p in prediction]
                    item[name] = score(points, window["gt_ground"])
                    item[name]["predictions"] = points
                item["linear"] = score(window["linear_ground"], window["gt_ground"])
                item["ade_change"] = item["after"]["ade"]-item["before"]["ade"]
                item["fde_change"] = item["after"]["fde"]-item["before"]["fde"]
                windows.append(item)
    if (frames != header["frame_count"] or frames != report["processed_frames"]
            or len(windows) != report["evaluated_windows"]
            or available["before"] != len(report["windows"]) or available["after"] != available["before"]):
        raise ValueError("Incomplete replay or changed window availability")
    return dict(source=report["source"], source_sha256=report["source_sha256"], scene=report["scene"],
                reference=str(reference.resolve()), reference_sha256=sha256(reference),
                observations_sha256=sha256(reference.with_suffix(".jsonl")),
                processed_frames=frames, evaluated_windows=len(windows),
                frozen_max_prediction_difference=max_difference, recovery_events=len(events),
                methods={name: metrics(windows, name) for name in ("before", "after", "linear")},
                windows=windows, events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    factory = frozen_factory(args.baseline_src)
    clips = []
    for reference in args.reference:
        clip = replay(reference, factory)
        clips.append(clip)
        print(json.dumps({k:clip[k] for k in ("source", "evaluated_windows", "methods", "recovery_events")}), flush=True)
    if len({clip["scene"] for clip in clips}) != 1 or len({clip["source_sha256"] for clip in clips}) != len(clips):
        raise ValueError("Do not pool scenes or repeat input videos")
    windows = [window for clip in clips for window in clip["windows"]]
    methods = {name:metrics(windows, name) for name in ("before", "after", "linear")}
    counts = {"improved":sum(w["ade_change"] < -1e-9 for w in windows),
              "worsened":sum(w["ade_change"] > 1e-9 for w in windows),
              "unchanged":sum(abs(w["ade_change"]) <= 1e-9 for w in windows)}
    summary = dict(schema=1, evaluated_windows=len(windows), videos=len(clips), methods=methods,
                   counts=counts, improvement_percent={key:100*(1-methods["after"][key]/methods["before"][key]) for key in ("ade", "fde")},
                   recovery_events=sum(c["recovery_events"] for c in clips),
                   protocol="Identical observations, fixed GT associations/windows, no trimming; disabled recovery verified bit-identical to frozen x/P at every frame; no test-split tuning; no end-to-end FPS claim from replay",
                   implementation_sha256={name:sha256(Path(__file__).resolve().parents[1]/name) for name in ("ekf.py", "forecast_motion.py")},
                   baseline_sha256={name:sha256(args.baseline_src/name) for name in ("ekf.py", "forecast_motion.py")},
                   per_clip=[{k:v for k,v in c.items() if k not in ("windows", "events")} for c in clips])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, data in (("summary.json", summary), ("windows.json", windows),
                           ("events.json", [{"source":clip["source"], **event} for clip in clips for event in clip["events"]])):
        (args.output_dir/filename).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    write_windows_csv(args.output_dir/"windows.csv", windows)
    print(json.dumps({k:summary[k] for k in ("evaluated_windows", "methods", "counts", "improvement_percent", "recovery_events")}, indent=2))


if __name__ == "__main__":
    main()
