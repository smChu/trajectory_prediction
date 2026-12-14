"""Benchmark rendering/runtime changes with exact observation and forecast checks."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

from src.dataset.benchmark_linear_ekf import observation_digest
from src.dataset.evaluate import processing_speed_summary

ROOT = Path(__file__).resolve().parents[2]


def assert_same_predictions(before, after):
    """Reject changed input configuration, GT cohorts, coordinates or metrics."""
    for key in ("configuration", "source_sha256", "processed_frames", "complete_video",
                "q_diagonal", "r_diagonal", "p0_diagonal", "forecast_mode", "motion_reacquisition"):
        if before[key] != after[key]:
            raise ValueError(f"Runtime comparison changed {key}")
    if not before["complete_video"] or not before["evaluated_windows"]:
        raise ValueError("Need a complete video with scored windows")
    # Includes every window, GT/predicted/CV coordinates and covariance coverage.
    if before["windows"] != after["windows"] or before["metrics"] != after["metrics"]:
        raise ValueError("Window/forecast/metric values changed")
    if before["current_position"] != after["current_position"]:
        raise ValueError("Current posterior position estimates changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not (args.baseline_src/"__init__.py").is_file() or not (args.baseline_src/"dataset/track.py").is_file():
        parser.error("--baseline-src must contain a complete pre-change src package")
    if len({source.resolve() for source in args.source}) != len(args.source):
        parser.error("Do not repeat the same --source")
    if any(not source.is_file() for source in args.source):
        parser.error("All --source videos must exist")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    reports, sources = defaultdict(list), []
    for source in args.source:
        source = source.resolve()
        initial, digest = None, None
        grouped = defaultdict(list)
        for repeat in range(args.repeats):
            order = ("before", "after") if repeat % 2 == 0 else ("after", "before")
            for name in order:
                tag = f"{source.stem}_{name}_{repeat+1:02d}"
                output = args.output_dir/f"{tag}.json"
                command = [sys.executable, "-B", str(ROOT/"src/dataset/runtime_snapshot.py")]
                if name == "before":
                    command += ["--snapshot", str(args.baseline_src.resolve())]
                command += ["--source", str(source), "--device", args.device,
                            "--no-display", "--no-save", "--evaluate", "--measure-predictor-latency",
                            "--evaluation-output", str(output),
                            "--observations-output", str(output.with_suffix(".jsonl"))]
                if name == "after":
                    command += ["--pipeline-detection"]
                print(f"{name} {repeat+1}/{args.repeats}: {source.name}", flush=True)
                with output.with_suffix(".log").open("x") as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                report = json.loads(output.read_text())
                current_digest = observation_digest(output.with_suffix(".jsonl"))
                if initial is None:
                    initial, digest = report, current_digest
                assert_same_predictions(initial, report)
                if current_digest != digest:
                    raise ValueError("DeepSORT measurements/IDs/GT associations changed")
                grouped[name].append(report)
                reports[name].append(report)
                print(f"  {report['processing_speed']['processing_fps']:.2f} FPS, exact coordinates/metrics preserved", flush=True)
        sources.append(dict(source=str(source), evaluated_windows=initial["evaluated_windows"],
                            metrics=initial["metrics"], observations_sha256=digest,
                            processing_speed={name:processing_speed_summary(items) for name,items in grouped.items()},
                            per_run_fps={name:[r["processing_speed"]["processing_fps"] for r in items] for name,items in grouped.items()}))
    summary = dict(sources=sources, repeats=args.repeats,
                   processing_speed={name:processing_speed_summary(items) for name,items in reports.items()},
                   exact_observations_gt_windows_predictions_metrics=True,
                   evaluated_windows=sum(s["evaluated_windows"] for s in sources),
                   scope="GPU detection, MARS, DeepSORT, EKF with reacquisition, full 12-step covariance, GT evaluation, identical trajectory overlays, state logs and observation IO; no display/video save; repeated fresh processes in alternating order",
                   limitations="Representative complete videos, not a full-split FPS result or camera-to-display latency guarantee; repeats do not multiply accuracy samples",
                   environment={key:os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS")})
    (args.output_dir/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
