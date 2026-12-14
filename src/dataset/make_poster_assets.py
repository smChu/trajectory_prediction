"""Build reproducible poster plots and tables from an existing matched benchmark."""

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
import zipfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "trajectory-matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

BLUE, ROSE, INK, GRAY = "#32699C", "#A34F5D", "#222222", "#929292"


def save(fig, directory, name):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(directory / f"{name}.{extension}", dpi=400, facecolor="white")
    plt.close(fig)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#E8E8E8", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10, length=3)


def draw_trajectory(ax, case, limits, label):
    w, history = case["window"], np.array(case["history"])
    origin = history[-1]
    history = history - origin
    gt = np.array(w["gt_ground"]) - origin
    linear = np.array(w["linear_ground"]) - origin
    ekf = np.array(w["predicted_ground"]) - origin
    ax.plot(*history.T, color=GRAY, linestyle=":", marker=".", markersize=4, linewidth=1.4)
    ax.plot(*gt.T, color=INK, linewidth=2, marker="o", markersize=3,
            markerfacecolor="white", markeredgewidth=0.7)
    ax.plot(*linear.T, color=BLUE, linestyle="--", linewidth=2, marker="s",
            markersize=3, markevery=3)
    ax.plot(*ekf.T, color=ROSE, linewidth=2.2, marker="o", markersize=3, markevery=3)
    ax.scatter([0], [0], marker="*", color=INK, s=90, zorder=6)
    for positions, color in ((gt, INK), (linear, BLUE), (ekf, ROSE)):
        ax.scatter(*positions[-1], s=56, facecolor="white", edgecolor=color, linewidth=1.5, zorder=5)
    ax.set_title(f"{label}\nTrack {w['track_id']} | start frame {w['start_frame_idx']}",
                 fontsize=12, linespacing=1.6, pad=11)
    ax.set_xlabel("Relative ground X (scene units)", fontsize=10, labelpad=6)
    ax.set_ylabel("Relative ground Y (scene units)", fontsize=10, labelpad=6)
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    tidy(ax)
    ax.text(0.5, -0.39,
            f"ADE   Linear {w['linear']['ade']:.3f} / EKF {w['ekf']['ade']:.3f}\n"
            f"FDE   Linear {w['linear']['fde']:.3f} / EKF {w['ekf']['fde']:.3f}",
            ha="center", va="top", transform=ax.transAxes, fontsize=10, linespacing=1.6)


def trajectory_legend(fig, y, ncol=5, fontsize=10):
    handles = [Line2D([], [], color=GRAY, linestyle=":", marker=".", label="Past observations"),
               Line2D([], [], color=INK, marker="o", markerfacecolor="white", label="Future GT"),
               Line2D([], [], color=BLUE, linestyle="--", marker="s", label="Linear"),
               Line2D([], [], color=ROSE, marker="o", label="EKF (Ours)"),
               Line2D([], [], color=INK, linestyle="", marker="*", markersize=9,
                      label="Last observation (t)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=ncol, frameon=False, fontsize=fontsize, columnspacing=1.6, handlelength=2)


def draw_horizon(ax, means, summary, title=True):
    frames = np.arange(1, summary["horizon_frames"] + 1)
    for method, color, style, marker, name in (
            ("linear", BLUE, "--", "s", "Linear"), ("ekf", ROSE, "-", "o", "EKF (Ours)")):
        values = means[method]
        ax.plot(frames, values, color=color, linestyle=style, marker=marker,
                linewidth=2.1, markersize=4, label=name)
        ax.annotate(f"{values[-1]:.4f}", (frames[-1], values[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", color=color,
                    fontweight="bold", fontsize=10)
    ax.set_xlim(0.7, frames[-1] + 2.5)
    ax.set_ylim(0, np.ceil(max(v.max() for v in means.values()) * 1.12 * 10) / 10)
    ax.set_xticks([1, 3, 6, 9, 12])
    ax.set_xlabel("Prediction horizon (frames)", fontsize=11)
    ax.set_ylabel("Mean position error (scene units)", fontsize=10)
    if title:
        ax.set_title("Prediction Error by Horizon", fontsize=14, pad=13)
    tidy(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, fontsize=10)


def draw_table(ax, summary, detailed=False):
    ax.set_axis_off()
    if detailed:
        fields = [("ade", "ADE ↓", 4), ("fde", "FDE ↓", 4),
                  ("processing_fps", "FPS ↑", 2), ("mean_prediction_ms", "Mean ms ↓", 3),
                  ("p95_prediction_ms", "P95 ms ↓", 3), ("miss_rate_percent", "MR (%) ↓", 2)]
        positions = [0.02, 0.27, 0.39, 0.51, 0.65, 0.79, 0.94]
    else:
        fields = [("ade", "ADE ↓", 4), ("fde", "FDE ↓", 4), ("processing_fps", "FPS ↑", 2)]
        positions = [0.02, 0.47, 0.70, 0.93]
    ax.text(0.5, 0.95, "Comparison of Linear and EKF", ha="center", fontsize=14,
            transform=ax.transAxes)
    for y, width in ((0.85, 1.1), (0.67, 0.7), (0.27, 1.1)):
        ax.plot([0, 1], [y, y], transform=ax.transAxes, color=INK, linewidth=width)
    ax.text(positions[0], 0.74, "Method", fontsize=12, transform=ax.transAxes)
    for position, (_, name, _) in zip(positions[1:], fields):
        ax.text(position, 0.74, name, ha="center", fontsize=11, transform=ax.transAxes)
    for method, name, y in (("linear", "Linear", 0.54), ("ekf", "EKF (Ours)", 0.36)):
        ax.text(positions[0], y, name, fontsize=12, transform=ax.transAxes)
        for position, (key, _, digits) in zip(positions[1:], fields):
            value = summary["methods"][method][key]
            values = [summary["methods"][m][key] for m in ("linear", "ekf")]
            best = max(values) if key == "processing_fps" else min(values)
            ax.text(position, y, f"{value:.{digits}f}", ha="center", fontsize=12,
                    fontweight="bold" if value == best else "normal", transform=ax.transAxes)
    ade = 100 * (1 - summary["methods"]["ekf"]["ade"] / summary["methods"]["linear"]["ade"])
    fde = 100 * (1 - summary["methods"]["ekf"]["fde"] / summary["methods"]["linear"]["fde"])
    ax.text(0.5, 0.10, f"ADE reduced by {ade:.1f}%  |  FDE reduced by {fde:.1f}%",
            ha="center", color=ROSE, fontsize=11, fontweight="bold", transform=ax.transAxes)


def build(benchmark, output):
    benchmark, output = benchmark.resolve(), output.resolve()
    summary = json.loads((benchmark / "summary.json").read_text())
    report = json.loads((benchmark / "ekf_01.json").read_text())
    windows = [w for w in report["windows"] if w["status"] == "evaluated"]
    if not report["complete_video"] or report["source_sha256"] != summary["source_sha256"]:
        raise ValueError("Incomplete or mismatched evaluation report")
    observations = [json.loads(line) for line in (benchmark / "ekf_01.jsonl").read_text().splitlines()]
    if observations[0]["source_sha256"] != summary["source_sha256"]:
        raise ValueError("Observation source mismatch")
    means = {}
    for method, key in (("linear", "linear_ground"), ("ekf", "predicted_ground")):
        errors = np.linalg.norm(np.array([w[key] for w in windows]) -
                                np.array([w["gt_ground"] for w in windows]), axis=2)
        if not np.isfinite(errors).all() or errors.shape != (len(windows), 12):
            raise ValueError("Invalid future coordinates")
        if not np.allclose(errors, [w[method]["errors_by_offset"] for w in windows]):
            raise ValueError("Coordinate errors disagree with stored errors")
        means[method] = errors.mean(axis=0)
        expected = summary["methods"][method]
        if (expected["evaluated_windows"] != len(windows)
                or not np.isclose(means[method].mean(), expected["ade"])
                or not np.isclose(means[method][-1], expected["fde"])):
            raise ValueError("Curves disagree with summary metrics")

    def history(w):
        t, tid = w["start_frame_idx"], w["track_id"]
        return [o["ground_position"] for row in observations[1:]
                if t - 20 <= row["frame_idx"] <= t and row["associations"].get(str(tid)) == w["gt_id"]
                for o in row["observations"] if o["track_id"] == tid][-9:]

    eligible = [w for w in windows if w["has_measurement_at_start"] and len(history(w)) == 9]
    displacement = lambda w: np.linalg.norm(np.array(w["gt_ground"])[-1] - w["gt_ground"][0])
    median_motion = np.median([displacement(w) for w in windows])
    median_ade = np.median([w["ekf"]["ade"] for w in windows])
    moving = [w for w in eligible if displacement(w) >= median_motion]
    walking = min(moving, key=lambda w: abs(w["ekf"]["ade"] - median_ade))
    challenging = max((w for w in eligible if w["ekf"]["ade"] > w["linear"]["ade"]),
                      key=lambda w: w["ekf"]["ade"])
    cases = [{"window": w, "history": history(w)} for w in (walking, challenging)]
    points = np.vstack([np.vstack([c["history"], c["window"]["gt_ground"],
                                  c["window"]["linear_ground"], c["window"]["predicted_ground"]])
                        - c["history"][-1] for c in cases])
    low, high = points.min(axis=0), points.max(axis=0)
    pad = np.maximum((high - low) * 0.15, 0.10)
    limits = [(low[i] - pad[i], high[i] + pad[i]) for i in (0, 1)]
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11,
                         "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
                         "pdf.fonttype": 42, "svg.fonttype": "path"})
    labels = ["(a) Walking example", "(b) Challenging example"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.34, top=0.71, wspace=0.30)
    fig.suptitle("Trajectory Comparison", fontsize=17, y=0.97)
    trajectory_legend(fig, 0.90)
    for ax, case, label in zip(axes, cases, labels):
        draw_trajectory(ax, case, limits, label)
    fig.text(0.5, 0.035,
             "Predictions fixed at t for the next 12 frames (0.50 s). Origin: last observation at t. Open circles: future endpoints.",
             ha="center", fontsize=9, color="#555555")
    save(fig, output, "01_results_trajectories")
    for i, (case, label) in enumerate(zip(cases, labels)):
        fig, ax = plt.subplots(figsize=(6.6, 4.7))
        fig.subplots_adjust(left=0.13, right=0.97, bottom=0.30, top=0.64)
        draw_trajectory(ax, case, limits, label)
        trajectory_legend(fig, 0.99, ncol=3, fontsize=9)
        save(fig, output, f"01{'a' if i == 0 else 'b'}_trajectory")

    fig, ax = plt.subplots(figsize=(6, 3.1))
    fig.subplots_adjust(left=0.05, right=0.96, bottom=0.20, top=0.91)
    draw_table(ax, summary)
    fig.text(0.5, 0.055, "Distances: scene units | 69 matched windows | FPS: 5 full-video runs",
             ha="center", fontsize=9, color="#555555")
    save(fig, output, "02_metrics_table")

    fig, ax = plt.subplots(figsize=(6, 4))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.22, top=0.85)
    draw_horizon(ax, means, summary)
    fig.text(0.15, 0.055, "69 matched windows, one video | 12 frames = 0.50 s", fontsize=9.5, color="#555555")
    save(fig, output, "03_horizon_error")

    fig, ax = plt.subplots(figsize=(11.5, 3.2))
    fig.subplots_adjust(left=0.035, right=0.98, bottom=0.25, top=0.91)
    draw_table(ax, summary, detailed=True)
    fig.text(0.5, 0.105, "ADE/FDE: scene units. MR: FDE > 1.0 scene unit. Mean/P95: predictor ms per video frame (all active IDs).",
             ha="center", fontsize=9)
    fig.text(0.5, 0.04, "Prediction timing excludes detection/tracking. FPS measures full processing. Accuracy: 69 windows; timing: 5 runs.",
             ha="center", fontsize=9, color="#555555")
    save(fig, output, "04_metrics_detailed_optional")

    fig = plt.figure(figsize=(12, 8.6))
    fig.text(0.035, 0.965, "Results", fontsize=19, fontweight="bold", color=ROSE)
    trajectory_legend(fig, 0.932)
    for rect, case, label in zip(([0.08, 0.59, 0.39, 0.21], [0.59, 0.59, 0.39, 0.21]), cases, labels):
        draw_trajectory(fig.add_axes(rect), case, limits, label)
    fig.text(0.5, 0.43, "Fixed 12-frame forecasts (0.50 s); coordinates relative to the last observation at t.",
             ha="center", fontsize=10, color="#555555")
    fig.text(0.035, 0.375, "Metrics", fontsize=19, fontweight="bold", color=ROSE)
    draw_table(fig.add_axes([0.035, 0.075, 0.435, 0.255]), summary)
    draw_horizon(fig.add_axes([0.59, 0.105, 0.39, 0.225]), means, summary)
    fig.text(0.5, 0.025, "One VIRAT 0102 video | 69 matched evaluation windows | 12 future frames | distances in scene units",
             ha="center", fontsize=10, color="#555555")
    save(fig, output, "00_layout_preview")

    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        fields = ["ade", "fde", "processing_fps", "mean_prediction_ms", "p95_prediction_ms", "miss_rate_percent"]
        writer.writerow(["method", *fields])
        for method in ("linear", "ekf"):
            writer.writerow([method, *(summary["methods"][method][f] for f in fields)])
    with (output / "horizon_error.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["future_frame", "seconds", "linear_mean_error", "ekf_mean_error", "windows"])
        for i in range(12):
            writer.writerow([i + 1, (i + 1) * summary["horizon_seconds"] / 12,
                             means["linear"][i], means["ekf"][i], len(windows)])
    (output / "source_and_selection.json").write_text(json.dumps({
        "benchmark": str(benchmark), "source_sha256": summary["source_sha256"],
        "units": summary["units"], "windows": len(windows),
        "selection_rules": {"walking": "Nearest overall median EKF ADE among windows with GT displacement at least the overall median, actual start observation and 9 matched past observations.",
                            "challenging": "Largest EKF ADE among windows where EKF ADE exceeds Linear ADE, with actual start observation and 9 matched past observations."},
        "plot_coordinates": "All points translated by last observed position at t; no rotation or scaling. Same limits and equal axis scale for both cases. Only observations at or before t are shown.",
        "cases": cases, "summary": summary,
    }, indent=2) + "\n")
    (output / "사용안내.md").write_text(f"""# 포스터 삽입 자료

- `01_results_trajectories`: Results에 넣을 궤적 비교 2개. 개별 그림은 `01a`, `01b`.
- `02_metrics_table`: 기존 ADE/FDE/FPS 표를 대체하는 이미지.
- `03_horizon_error`: Metrics 표 오른쪽에 넣을 미래 시점별 평균 오차.
- `00_layout_preview`: 위 자료를 함께 배치한 미리보기.
- `04_metrics_detailed_optional`: 공간이 있을 때 사용하는 6개 지표 표. 기존 3개 지표 표와 택일.
- 모든 그림은 PNG(400 dpi), PDF, SVG 제공. 원자료는 CSV 및 JSON에 기록.

## 바로 사용할 캡션

Results: 동일한 시점에서 계산한 미래 12프레임(약 0.50초)의 Linear 및 EKF 예측 궤적을 GT와 비교하였다. 회색은 과거 관측, 별은 예측 시점의 마지막 관측, 빈 원은 미래 구간의 끝점이다. 두 그림은 동일한 축 범위와 X/Y 단위 길이를 사용하였다.

(a) 보행 사례: Track {walking['track_id']}, 시작 프레임 {walking['start_frame_idx']}. 이동량이 전체 중앙값 이상인 구간 중 EKF ADE가 전체 중앙값에 가장 가까운 사례이다.

(b) 어려운 사례: Track {challenging['track_id']}, 시작 프레임 {challenging['start_frame_idx']}. EKF ADE가 Linear보다 큰 구간 중 EKF ADE가 가장 큰 사례이다. 특정 실패 원인은 이 그림만으로 단정하지 않는다.

Metrics: VIRAT 0102의 한 영상에서 동일한 69개 평가 구간을 비교하였다. 예측 길이는 12프레임이며 ADE/FDE 단위는 scene units이다. EKF는 Linear 대비 ADE 25.9%, FDE 28.9% 감소했으며 처리 속도는 26.80 FPS였다. FPS는 5회 전체 처리 측정값이고, 정확도 표본 수를 반복 횟수만큼 늘리지 않았다.

오차 그래프: 미래 각 시점에서 GT와 예측 위치 사이의 유클리드 거리를 동일한 69개 구간에 걸쳐 평균하였다. 마지막 점은 FDE와 일치한다. 이 평가에서는 모든 미래 시점에서 EKF 평균 오차가 Linear보다 작았다.

주의: scene units는 물리 단위(m)가 확인되지 않은 지면 좌표 단위이다. 한 영상의 결과이며 전체 데이터셋 평가로 표현하지 않는다. 과거 관측은 원시 검출이 아닌 DeepSORT 갱신 박스 하단 중앙의 지면 좌표이다. 선택 사례는 성능에 따라 선정했으며 전체 사례의 우열은 집계 표로 판단한다.

## 재생성

```bash
.venv/bin/python src/dataset/make_poster_assets.py --benchmark-dir {benchmark} --output-dir {output}
```
""", encoding="utf-8")
    archive = output.parent / "poster_assets.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.iterdir()):
            bundle.write(path, arcname=f"poster_assets/{path.name}")
    print(f"Saved poster assets: {output}")
    print(f"Bundle: {archive}")
    print(f"Verified coordinate errors, ADE/FDE and sample count for {len(windows)} matched windows.")
    print("Cases:", [(w["track_id"], w["start_frame_idx"]) for w in (walking, challenging)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/poster/poster_assets"))
    args = parser.parse_args()
    build(args.benchmark_dir, args.output_dir)
