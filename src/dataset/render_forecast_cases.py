"""Render the original good/bad cases and a remaining challenging window."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/trajectory-forecast-matplotlib")
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.dataset.homography import load_virat_homography
from src.dataset.forecast import ground_to_pixels


COLORS = dict(legacy="#bc4040", adaptive="#16855a", linear="#32699c", gt="#202020", history="#999999")


def render_case_figure(cases, directory):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.subplots_adjust(left=.07, right=.98, top=.83, bottom=.08, wspace=.30, hspace=.38)
    fig.suptitle("Forecast analysis: fixed original cases and a remaining failure", fontsize=17, y=.98)
    handles = [Line2D([], [], color=COLORS[name], label=label, linestyle=style, linewidth=2)
               for name, label, style in (("gt", "Ground truth", "-"), ("legacy", "Before EKF", "-"),
                                          ("adaptive", "Improved EKF", "--"), ("linear", "Raw linear", ":"),
                                          ("history", "Observed history", ":"))]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .94), ncol=5, frameon=False)
    for column, (title, window) in enumerate(cases):
        ax = axes[0, column]
        history = np.array([item["position"] for item in window["history"]])
        origin = history[-1]
        ax.plot(*(history-origin).T, color=COLORS["history"], linestyle=":", marker=".")
        target = np.vstack((window["gt_current"], window["gt_future"]))-origin
        ax.plot(*target.T, color=COLORS["gt"], marker="o", markersize=3, linewidth=1.8)
        for method, style, key in (("legacy", "-", "predictions"), ("adaptive", "--", "predictions"),
                                    ("linear", ":", None)):
            points = window[method][key] if key else window["linear_predictions"]
            start = window["forecast_state"][:2] if method == "adaptive" else window["state"][:2] if method == "legacy" else origin
            points = np.vstack((start, points))-origin
            ax.plot(*points.T, color=COLORS[method], linestyle=style, linewidth=2., marker=".", markersize=3)
            ax.scatter(*points[-1], s=45, facecolor="white", edgecolor=COLORS[method], zorder=5)
        ax.scatter(*(np.array(window["state"][:2])-origin), marker="x", color=COLORS["legacy"], s=55, zorder=6)
        ax.scatter(*(np.array(window["forecast_state"][:2])-origin), marker="^", color=COLORS["adaptive"], s=45, zorder=6)
        ax.set_title(f"{title}\nTrack {window['track_id']} | frame {window['start_frame_idx']} ({window['seconds']:.2f} s)", fontsize=11)
        ax.set_xlabel("Relative ground X (scene units)")
        ax.set_ylabel("Relative ground Y")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(color="#eeeeee")
        ax = axes[1, column]
        for method, style in (("legacy", "-"), ("adaptive", "--"), ("linear", ":")):
            ax.plot(range(1, 13), window[method]["errors_by_offset"], color=COLORS[method], linestyle=style, linewidth=2)
        a, b = window["legacy"], window["adaptive"]
        ax.set_title(f"ADE {a['ade']:.3f} -> {b['ade']:.3f}\nFDE {a['fde']:.3f} -> {b['fde']:.3f}", fontsize=11)
        ax.set_xlabel("Future offset (frames)")
        ax.set_ylabel("Position error (scene units)")
        ax.set_xticks([1, 3, 6, 9, 12])
        ax.set_ylim(bottom=0)
        ax.grid(color="#eeeeee")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(directory/f"good_bad_cases.{extension}", dpi=220, facecolor="white")
    plt.close(fig)


def overlay_bad_case(window, directory, prefix="bad_case_frame161", context_video=True):
    matrix, _, _ = load_virat_homography(window["source"])
    inverse = np.linalg.inv(matrix)
    capture = cv2.VideoCapture(window["source"])
    frame_idx = window["start_frame_idx"]
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError("Cannot read the selected failure frame")
    paths = [("Ground truth", np.vstack((window["gt_current"], window["gt_future"])), (255, 255, 255)),
             ("Before EKF", np.vstack((window["state"][:2], window["legacy"]["predictions"])), (60, 60, 230)),
             ("Improved EKF", np.vstack((window["forecast_state"][:2], window["adaptive"]["predictions"])), (80, 220, 80))]
    pixels_for_crop = []
    for _, points, color in paths:
        pixels, valid, _ = ground_to_pixels(points, inverse)
        if not valid.all():
            raise ValueError("Selected trajectory cannot be projected")
        pixels_for_crop.extend(pixels.tolist())
        pixels = np.rint(pixels).astype(np.int32)
        cv2.polylines(frame, [pixels.reshape(-1, 1, 2)], False, color, 3, cv2.LINE_AA)
        cv2.circle(frame, tuple(pixels[-1]), 5, color, -1, cv2.LINE_AA)
    for box, color in ((window["observation"]["bbox_tlwh"], (0, 220, 255)), (window["gt_box"], (255, 255, 255))):
        x, y, width, height = map(float, box)
        cv2.rectangle(frame, (round(x), round(y)), (round(x+width), round(y+height)), color, 2)
        pixels_for_crop.extend([[x, y], [x+width, y+height]])
    cv2.rectangle(frame, (12, 12), (750, 128), (20, 20, 20), -1)
    lines = [(f"Fixed forecast: track {window['track_id']}, frame {frame_idx}, next 12 frames", (255, 255, 255)),
             (f"Before: ADE {window['legacy']['ade']:.3f}  FDE {window['legacy']['fde']:.3f}", (60, 60, 230)),
             (f"Improved: ADE {window['adaptive']['ade']:.3f}  FDE {window['adaptive']['fde']:.3f}", (80, 220, 80)),
             ("White: GT  |  Yellow box: tracker observation", (0, 220, 255))]
    for row, (label, color) in enumerate(lines):
        cv2.putText(frame, label, (22, 37+row*26), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(directory/f"{prefix}.png"), frame)
    points = np.array(pixels_for_crop)
    low, high = points.min(axis=0)-60, points.max(axis=0)+60
    x0, y0 = np.maximum(low.astype(int), 0)
    x1, y1 = np.minimum(high.astype(int), [frame.shape[1], frame.shape[0]])
    cv2.imwrite(str(directory/f"{prefix}_crop.png"), frame[y0:y1, x0:x1])
    if not context_video:
        capture.release()
        return

    # Original video context, with the same forecast frozen at its issue time.
    fps = capture.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(directory/"bad_case_context.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (frame.shape[1], frame.shape[0]))
    if not writer.isOpened():
        raise RuntimeError("Cannot create context video")
    start, end = max(0, frame_idx-24), frame_idx+36
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    try:
        for index in range(start, end+1):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError("Context video ended early")
            if frame_idx <= index <= frame_idx+12:
                for _, positions, color in paths:
                    pixels, valid, _ = ground_to_pixels(positions, inverse)
                    if valid.all():
                        cv2.polylines(image, [np.rint(pixels).astype(np.int32).reshape(-1, 1, 2)], False, color, 3, cv2.LINE_AA)
            text = f"Frame {index} | forecast issued at {frame_idx}: RED before / GREEN improved / WHITE GT"
            cv2.rectangle(image, (10, 12), (1220, 52), (20, 20, 20), -1)
            cv2.putText(image, text, (20, 39), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(image)
    finally:
        capture.release()
        writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prior-selection", type=Path, default=Path("runs/poster/poster_assets/source_and_selection.json"))
    args = parser.parse_args()
    windows = [w for directory in args.analysis_dir for w in json.loads((directory/"windows.json").read_text())]
    prior = json.loads(args.prior_selection.read_text())
    cases = []
    for title, case in zip(("Original good case", "Original challenging case"), prior["cases"]):
        previous = case["window"]
        matches = [w for w in windows if w["track_id"] == previous["track_id"]
                   and w["start_frame_idx"] == previous["start_frame_idx"] and Path(w["source"]).name == Path(prior["summary"]["source"]).name]
        if len(matches) != 1:
            raise ValueError("Original fixed good/bad case not found uniquely")
        cases.append((title, matches[0]))
    worse = [w for w in windows if w["ade_change"] > 1e-9]
    if worse:
        cases.append(("Largest remaining regression", max(worse, key=lambda w:w["ade_change"])))
        third_rule = "Largest ADE increase across all scored windows"
    else:
        challenging = [w for w in windows if w["legacy"]["ade"] > w["linear"]["ade"]]
        cases.append(("Largest remaining challenging error", max(challenging, key=lambda w:w["adaptive"]["ade"])))
        third_rule = "No scored regression; largest remaining adaptive ADE among baseline-worse-than-linear windows"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    render_case_figure(cases, args.output_dir)
    overlay_bad_case(cases[1][1], args.output_dir)
    overlay_bad_case(cases[2][1], args.output_dir,
                     prefix=f"remaining_case_frame{cases[2][1]['start_frame_idx']}", context_video=False)
    (args.output_dir/"selected_cases.json").write_text(json.dumps(
        dict(selection="Original two poster cases kept fixed; "+third_rule,
             cases=[dict(label=title, window=window) for title, window in cases]), indent=2, allow_nan=False))
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
