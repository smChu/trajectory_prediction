"""Export a poster figure from one matched Linear/EKF benchmark cohort."""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "trajectory-matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def export_figure(benchmark_dir, output_dir):
    benchmark_dir = benchmark_dir.resolve()
    summary = json.loads((benchmark_dir / "summary.json").read_text())
    # Repeats measure speed; they must not multiply the accuracy sample count.
    report_path = next(Path(p) for p in summary["reports"] if Path(p).name.startswith("ekf_"))
    report = json.loads((benchmark_dir / report_path.name).read_text())
    windows = [w for w in report["windows"] if w["status"] == "evaluated"]
    horizon = summary["horizon_frames"]
    if not windows or not report["complete_video"]:
        raise ValueError("Need a complete report with evaluated windows")
    if report["source_sha256"] != summary["source_sha256"]:
        raise ValueError("Benchmark and evaluation report use different videos")

    means = {}
    for method, coordinate_key in (("linear", "linear_ground"), ("ekf", "predicted_ground")):
        errors = np.asarray([w[method]["errors_by_offset"] for w in windows], dtype=float)
        coordinates = np.asarray([w[coordinate_key] for w in windows], dtype=float)
        gt = np.asarray([w["gt_ground"] for w in windows], dtype=float)
        if (errors.shape != (len(windows), horizon)
                or not np.isfinite(errors).all() or np.any(errors < 0)):
            raise ValueError(f"Invalid per-horizon errors for {method}")
        if not np.allclose(errors, np.linalg.norm(coordinates - gt, axis=2)):
            raise ValueError(f"Saved errors disagree with coordinates for {method}")
        means[method] = errors.mean(axis=0)
        expected = summary["methods"][method]
        if (expected["evaluated_windows"] != len(windows)
                or not np.isclose(means[method].mean(), expected["ade"])
                or not np.isclose(means[method][-1], expected["fde"])):
            raise ValueError(f"Curve disagrees with benchmark ADE/FDE for {method}")

    output_dir.mkdir(parents=True, exist_ok=True)
    offsets = np.arange(1, horizon + 1)
    seconds = offsets * summary["horizon_seconds"] / horizon
    with (output_dir / "horizon_error.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["future_frame", "seconds", "linear_mean_error", "ekf_mean_error", "windows"])
        writer.writerows(zip(offsets, seconds, means["linear"], means["ekf"], [len(windows)] * horizon))

    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 15,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    })
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.subplots_adjust(left=0.155, right=0.97, bottom=0.22, top=0.85)
    styles = {
        "linear": ("Linear", "#32699C", "--", "s"),
        "ekf": ("EKF (Ours)", "#A34F5D", "-", "o"),
    }
    for method, (label, color, linestyle, marker) in styles.items():
        values = means[method]
        ax.plot(offsets, values, label=label, color=color, linestyle=linestyle,
                linewidth=2.2, marker=marker, markersize=4.5,
                markeredgewidth=0.8, markeredgecolor="white")
        ax.annotate(f"{values[-1]:.4f}", (horizon, values[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center",
                    color=color, fontsize=11, fontweight="bold")
    ax.set_title("Prediction Error by Horizon", pad=13)
    ax.set_xlabel("Prediction horizon (frames)", labelpad=8)
    ax.set_ylabel("Mean position error (scene units)", labelpad=9)
    ax.set_xlim(0.7, horizon + 2.4)
    upper = max(float(values.max()) for values in means.values())
    ax.set_ylim(0, np.ceil(upper * 1.12 * 10) / 10)
    ax.set_xticks(sorted({1, horizon, *range(3, horizon, 3)}))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=3, color="#666666", labelsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=11, handlelength=2.7)
    fig.text(0.155, 0.055,
             f"{len(windows)} matched windows, one video | {horizon} frames = {summary['horizon_seconds']:.2f} s",
             fontsize=9.5, color="#555555")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"horizon_error.{extension}", dpi=400, facecolor="white")
    plt.close(fig)

    provenance = {
        "benchmark_summary": str(benchmark_dir / "summary.json"),
        "evaluation_report": str(benchmark_dir / report_path.name),
        "source": summary["source"], "source_sha256": summary["source_sha256"],
        "evaluated_windows": len(windows), "horizon_frames": horizon,
        "horizon_seconds": summary["horizon_seconds"], "units": summary["units"],
        "aggregation": "Mean Euclidean position error at each future offset over the same complete-GT windows; accuracy counted once across speed repeats.",
        "mean_errors": {k: v.tolist() for k, v in means.items()},
        "verification": "Distances recomputed from prediction/GT coordinates; curve mean equals ADE; final point equals FDE in benchmark summary.",
    }
    (output_dir / "horizon_error_source.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Saved PNG/PDF/SVG, CSV and source metadata to {output_dir.resolve()}")
    print(f"Verified {len(windows)} common windows; ADE/FDE agree with benchmark summary.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/poster/horizon_error"))
    args = parser.parse_args()
    export_figure(args.benchmark_dir, args.output_dir)
