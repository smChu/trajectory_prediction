"""Export four separate poster images for the adopted EKF and full validation cohort."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from src.dataset.make_poster_assets import GRAY, INK, ROSE, draw_table, tidy
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root, output):
    publication = root / "runs/benchmark/overleaf_cv_ekf_20261108_212349_762752/summary.json"
    experiment = root / "runs/benchmark/speed_reacquisition_20261108_194402_925842"
    summary = read(publication)
    windows_path = experiment / "final/windows.json"
    windows = read(windows_path)
    for item in summary["accuracy_scope"]["sources"]:
        assert digest(Path(item["path"])) == item["sha256"]
    references = {}
    hashes = {str(publication): digest(publication), str(windows_path): digest(windows_path)}
    for source in sorted({w["source"] for w in windows}):
        path = experiment / "exports" / f"{Path(source).stem}.json"
        report = read(path)
        assert report["source"] == source and report["complete_video"] and report["scene"] == "0102"
        references[source] = {(w["start_frame_idx"], w["track_id"], w["gt_id"]): w
                              for w in report["windows"] if w["status"] == "evaluated"}
        hashes[str(path)] = digest(path)
    assert len(references) == summary["accuracy_scope"]["videos"] == 29
    assert sum(map(len, references.values())) == len(windows) == 7593

    def reference(w):
        return references[w["source"]][w["start_frame_idx"], w["track_id"], w["gt_id"]]

    for w in windows:
        ref = reference(w)
        for method, key in (("ekf", "after"), ("linear", "linear")):
            predictions = w[key]["predictions"] if method == "ekf" else ref["linear_ground"]
            errors = np.linalg.norm(np.array(predictions) - np.array(ref["gt_ground"]), axis=1)
            np.testing.assert_allclose(errors, w[key]["errors_by_offset"], rtol=1e-10, atol=1e-10)
    means = {m: np.array([w[k]["errors_by_offset"] for w in windows]).mean(axis=0)
             for m, k in (("linear", "linear"), ("ekf", "after"))}
    for method, values in means.items():
        np.testing.assert_allclose([values.mean(), values[-1]],
                                   [summary["methods"][method]["ade"], summary["methods"][method]["fde"]],
                                   rtol=1e-10, atol=1e-10)
    movement = {id(w): float(np.linalg.norm(np.array(reference(w)["gt_ground"])[-1]
                                           - reference(w)["gt_ground"][0])) for w in windows}
    motion_low, motion_high = np.quantile(list(movement.values()), [0.5, 0.75])
    observation_cache = {}

    def history(w):
        source, t, tid, gid = w["source"], w["start_frame_idx"], w["track_id"], w["gt_id"]
        if source not in observation_cache:
            path = experiment / "exports" / f"{Path(source).stem}.jsonl"
            hashes[str(path)] = digest(path)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert rows[0]["source"] == source
            observation_cache[source] = rows[1:]
        return [(row["frame_idx"], obs["ground_position"]) for row in observation_cache[source]
                if t - 20 <= row["frame_idx"] <= t and row["associations"].get(str(tid)) == gid
                for obs in row["observations"] if obs["track_id"] == tid][-9:]

    cases = []
    for quantile in (0.1, 0.9):
        target = float(np.quantile([w["after"]["ade"] for w in windows], quantile))
        for w in sorted(windows, key=lambda w: abs(w["after"]["ade"] - target)):
            if (not motion_low <= movement[id(w)] <= motion_high
                    or not reference(w)["has_measurement_at_start"]):
                continue
            past = history(w)
            if (len(past) != 9 or past[-1][0] != w["start_frame_idx"]
                    or np.diff([frame for frame, _ in past]).max() > 3):
                continue
            cases.append({"quantile": quantile, "target_ade": target, "window": w,
                          "history_frames": [frame for frame, _ in past],
                          "history": [point for _, point in past],
                          "gt_ground": reference(w)["gt_ground"]})
            break
    assert len(cases) == 2
    clouds = [np.vstack([c["history"], c["gt_ground"], c["window"]["after"]["predictions"]])
              - np.array(c["history"][-1]) for c in cases]
    points = np.vstack(clouds)
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    span = np.maximum((high - low) * 1.25, 0.3)
    span[1] = max(span[1], span[0] * 0.55)
    limits = [(center[i] - span[i] / 2, center[i] + span[i] / 2) for i in (0, 1)]
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11,
                         "axes.edgecolor": "#555555", "axes.linewidth": 0.8})
    for case, title, name in zip(cases, ("Lower-error prediction example", "Higher-error prediction example"),
                                  ("01_results_lower_error", "02_results_higher_error")):
        w = case["window"]
        origin = np.array(case["history"][-1])
        past, gt, predicted = (np.array(values) - origin for values in
                                (case["history"], case["gt_ground"], w["after"]["predictions"]))
        fig = plt.figure(figsize=(6.6, 4.7))
        fig.text(0.53, 0.96, title, ha="center", fontsize=15)
        fig.text(0.53, 0.905, f"{Path(w['source']).stem}\nTrack {w['track_id']} | start frame {w['start_frame_idx']}",
                 ha="center", va="top", fontsize=9, linespacing=1.5, color="#555555")
        ax = fig.add_axes([0.145, 0.30, 0.81, 0.40])
        ax.plot(*past.T, color=GRAY, linestyle=":", marker=".", markersize=4, linewidth=1.5)
        ax.plot(*gt.T, color=INK, linewidth=1.8, marker="o", markersize=3.5, markerfacecolor="white")
        ax.plot(*predicted.T, color=ROSE, linewidth=2.2, marker="o", markersize=3.5, markevery=2)
        ax.scatter(0, 0, color=INK, marker="*", s=90, zorder=6)
        for positions, color in ((gt, INK), (predicted, ROSE)):
            ax.scatter(*positions[-1], s=65, facecolor="white", edgecolor=color, linewidth=1.6, zorder=5)
        ax.set(xlim=limits[0], ylim=limits[1], xlabel="Relative ground X (scene units)",
               ylabel="Relative ground Y (scene units)")
        ax.set_aspect("equal", adjustable="box")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        tidy(ax)
        handles = [Line2D([], [], color=GRAY, linestyle=":", marker=".", label="Past observations"),
                   Line2D([], [], color=INK, marker="o", markerfacecolor="white", label="Future GT"),
                   Line2D([], [], color=ROSE, marker="o", label="EKF (Ours)"),
                   Line2D([], [], color=INK, linestyle="", marker="*", markersize=9, label="Last observation (t)")]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.81),
                   ncol=2, frameon=False, fontsize=9, columnspacing=2)
        fig.text(0.54, 0.15, f"ADE {w['after']['ade']:.4f}   |   FDE {w['after']['fde']:.4f}   (scene units)",
                 ha="center", fontsize=11, fontweight="bold", color=ROSE)
        fig.text(0.54, 0.09, "Fixed 12-frame prediction (0.50 s). Open circles: future endpoints.", ha="center", fontsize=8.7)
        fig.text(0.54, 0.04, "Origin: last observation at t. Both examples use the same axis scale and limits.",
                 ha="center", fontsize=8.3, color="#555555")
        fig.savefig(output / f"{name}.png", dpi=400, facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    fig.subplots_adjust(left=0.05, right=0.96, bottom=0.25, top=0.91)
    draw_table(ax, summary)
    fig.text(0.5, 0.14, "ADE/FDE: 29 validation videos, 7,593 windows (scene units)", ha="center", fontsize=9, color="#555555")
    fig.text(0.5, 0.065, "FPS: 2 videos, 2 runs per method/video; GUI and video saving off", ha="center", fontsize=8.5, color="#555555")
    fig.savefig(output / "03_metrics_table.png", dpi=400, facecolor="white")
    plt.close(fig)

    previous = root / "runs/poster/poster_assets/03_horizon_error_updated"
    curve_source = read(previous.with_suffix(".source.json"))
    assert curve_source["windows_sha256"] == digest(windows_path)
    for method, values in means.items():
        np.testing.assert_allclose(values, curve_source["mean_errors"][method], rtol=1e-10, atol=1e-10)
    shutil.copyfile(previous.with_suffix(".png"), output / "04_horizon_error.png")
    shutil.copyfile(previous.with_suffix(".csv"), output / "horizon_error.csv")

    fig, ax = plt.subplots(figsize=(6.6, 2.1))
    ax.set_axis_off()
    fig.text(0.06, 0.81, "Evaluation Setup", fontsize=15, color=ROSE, fontweight="bold")
    for y, text in zip((0.62, 0.45, 0.28, 0.11), (
            "Accuracy: VIRAT Scene 0102 | 29 validation videos | 7,593 windows",
            "Prediction horizon: 12 frames (0.50 s) | Distance unit: scene units",
            "Runtime: 2 videos | 2 runs per method/video | Full pipeline FPS",
            "RTX 3050 Ti Laptop GPU + Intel Core i5-12500H | GUI / saving off")):
        fig.text(0.06, y, text, fontsize=10)
    fig.savefig(output / "05_evaluation_setup_optional.png", dpi=400, facecolor="white")
    plt.close(fig)
    (output / "sources_and_cases.json").write_text(json.dumps({
        "source_hashes": hashes, "accuracy_scope": summary["accuracy_scope"],
        "runtime_scope": summary["runtime_scope"], "mean_errors": {m: v.tolist() for m, v in means.items()},
        "selection": "Nearest overall 10th / 90th percentile of adopted EKF ADE among windows with GT displacement between overall 50th and 75th percentiles and 9 matched actual past observations, ending at t, with frame gaps <=3.",
        "movement_range": [motion_low, motion_high], "axis_limits": limits, "cases": cases,
    }, indent=2) + "\n")
    (output / "캡션_및_사용안내.md").write_text("""# 포스터 삽입 자료

01: Results 왼쪽. 개선된 EKF의 오차가 낮은 보행 사례. 회색은 과거 관측, 검정은 미래 GT, 붉은 선은 EKF의 고정 미래 예측이다.

02: Results 오른쪽. 개선된 EKF의 오차가 큰 보행 사례. 01과 동일한 축 범위와 X/Y 단위 길이를 사용한다. 그림만으로 실패 원인은 단정하지 않는다.

두 사례는 전체 EKF ADE의 10/90백분위에 가까운 구간에서 선정했다. 미래 GT 이동량은 전체 50~75백분위인 구간으로 제한해 비슷한 이동량을 비교했다. 대표적인 전체 성능은 03/04로 판단한다. 예측 시점 t의 마지막 관측을 원점으로 평행이동했으며 회전·크기 변경은 하지 않았다. 미래 관측은 모델 입력 이력에 표시하지 않았다.

03: Metrics 왼쪽. ADE/FDE는 validation 29개 영상·7,593개 고정 평가 구간, FPS는 대표 영상 2개에서 방법별 각 2회 전체 처리 측정 결과다. ADE 0.9%, FDE 3.4% 감소. EKF 34.78 FPS.

04: Metrics 오른쪽. 미래 1~12프레임 각각에서 GT 대비 유클리드 위치 오차를 동일한 7,593개 구간에 걸쳐 평균했다. 초반 1~5프레임은 Linear, 6~12프레임은 EKF 평균 오차가 더 작다. 마지막 점은 표의 FDE와 일치한다.

05: 실험 조건을 작게 붙이고 싶을 때 사용하는 선택 이미지다.

모든 거리는 scene units이며 미터로 확인되지 않았다. 모든 PNG는 400 dpi다. 그림의 예측 및 오차는 최신 채택 모델의 저장 좌표로 검증했다. 본 자료는 test 결과가 아니다.
""", encoding="utf-8")
    archive = output.parent / "poster_current_images.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.iterdir()):
            bundle.write(path, arcname=f"poster_current_images/{path.name}")
    print("Output:", output)
    print("Archive:", archive)
    for c in cases:
        w = c["window"]
        print("Case:", c["quantile"], Path(w["source"]).stem, w["track_id"], w["start_frame_idx"], w["after"]["ade"], w["after"]["fde"])
    print("Verified: all 7593 coordinate errors, matching cohort and summary ADE/FDE.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/poster/current_images"))
    args = parser.parse_args()
    build(Path(__file__).resolve().parents[2], args.output_dir.resolve())
