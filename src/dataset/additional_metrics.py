"""Compute MR, jerk and observed-track ID switches from saved validation outputs."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.dataset.estimate_r import ROOT, iou_matrix, load_gt, sha256


BASE = ROOT / 'runs/benchmark/speed_reacquisition_20261108_194402_925842'
MANIFEST = ROOT / 'runs/evaluation/original_gt_split_0102.json'


def average_jerk(points, fps):
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (12, 2) or not np.isfinite(points).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError('Expected 12 finite 2D positions and positive video FPS')
    return float(np.linalg.norm(np.diff(points, n=3, axis=0) * fps**3, axis=1).mean())


def matches(targets, observations, threshold):
    if not targets or not observations:
        return []
    scores = iou_matrix([box for _, box in targets], [o['bbox_tlwh'] for o in observations])
    valid = scores >= threshold
    # Maximize valid match count first, then summed IoU among equally sized matchings.
    cost = np.where(valid, -(min(scores.shape) + 1 + scores), 0.)
    rows, cols = linear_sum_assignment(cost)
    return [(int(targets[i][0]), int(observations[j]['track_id']))
            for i, j in zip(rows, cols) if valid[i, j]]


def count_switches(frame_matches):
    last_track = {}
    count = 0
    for frame in frame_matches:
        for gt_id, track_id in frame:
            if gt_id in last_track and last_track[gt_id] != track_id:
                count += 1
            last_track[gt_id] = track_id
    return count


def calculate(tau, iou_threshold):
    if not np.isfinite(tau) or tau < 0 or not np.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError('tau must be nonnegative and IoU must be in (0, 1]')
    manifest = json.loads(MANIFEST.read_text())
    entries = [v for v in manifest['videos'] if v['scene'] == '0102' and v['split'] == 'validation']
    if len(entries) != 29:
        raise ValueError('Expected the original 29-video validation split')
    windows = json.loads((BASE / 'final/windows.json').read_text())
    by_source = {}
    for w in windows:
        key = (Path(w['source']).name, w['start_frame_idx'], w['end_frame_idx'], w['track_id'], w['gt_id'])
        if key in by_source:
            raise ValueError(f'Duplicate prediction window: {key}')
        by_source[key] = w
    if len(by_source) != 7593:
        raise ValueError('Expected the original 7,593 unique evaluation windows')
    values = {'linear': {'misses': 0, 'jerk': []}, 'ekf': {'misses': 0, 'jerk': []}}
    visited = set()
    videos = []
    for entry in entries:
        source = ROOT / entry['source']
        reference = BASE / 'exports' / (source.stem + '.json')
        report = json.loads(reference.read_text())
        fps = float(report['fps'])
        if (not report['complete_video'] or report['horizon_frames'] != 12
                or report['processed_frames'] != entry['frames'] or abs(fps - entry['fps']) > 1e-6
                or sha256(source) != report['source_sha256']):
            raise ValueError(f'Video, frame count, FPS or report mismatch: {source.name}')
        gt, info = load_gt(source, entry['frames'])
        if info['sha256'] != entry['annotation_sha256'] or info['sha256'] != report['annotation']['sha256']:
            raise ValueError(f'GT annotation mismatch: {source.name}')
        for old in report['windows']:
            if old['status'] != 'evaluated':
                continue
            key = (source.name, old['start_frame_idx'], old['end_frame_idx'], old['track_id'], old['gt_id'])
            if key not in by_source or key in visited:
                raise ValueError(f'Inconsistent evaluation cohort: {key}')
            w = by_source[key]
            visited.add(key)
            for method, stored, coords in (
                    ('linear', w['linear'], old['linear_ground']),
                    ('ekf', w['after'], w['after']['predictions'])):
                fde = float(stored['fde'])
                if not np.isfinite(fde):
                    raise ValueError(f'Invalid FDE: {key}')
                if method == 'linear' and not np.isclose(fde, old['linear']['fde'], rtol=0, atol=1e-10):
                    raise ValueError(f'Linear FDE changed: {key}')
                values[method]['misses'] += int(fde > tau)
                values[method]['jerk'].append(average_jerk(coords, fps))
        export = reference.with_suffix('.jsonl')
        with export.open() as stream:
            header = json.loads(next(stream))
            for field in ('source_sha256', 'configuration'):
                if header[field] != report[field]:
                    raise ValueError(f'Track export {field} mismatch: {source.name}')
            if header['annotation_sha256'] != info['sha256'] or header['frame_count'] != entry['frames']:
                raise ValueError(f'Track export GT/frame mismatch: {source.name}')
            frame_pairs = []
            for frame, line in enumerate(stream):
                row = json.loads(line)
                if row['frame_idx'] != frame:
                    raise ValueError(f'Missing or out-of-order frame: {source.name} {frame}')
                frame_pairs.append(matches(gt.get(frame, []), row['observations'], iou_threshold))
        if len(frame_pairs) != entry['frames']:
            raise ValueError(f'Incomplete track export: {source.name}')
        ids = {person for targets in gt.values() for person, _ in targets}
        videos.append({'video': source.name, 'frames': entry['frames'], 'fps': fps,
                       'gt_unique_ids': len(ids), 'gt_person_frames': sum(map(len, gt.values())),
                       'idsw': count_switches(frame_pairs)})
    if len(visited) != 7593 or visited != set(by_source):
        raise ValueError('Reference and replay windows do not match exactly')
    results = {}
    for name, item in values.items():
        if len(item['jerk']) != len(visited):
            raise ValueError(f'Missing prediction coordinates: {name}')
        results[name] = {'windows': len(visited), 'misses': item['misses'],
                         'mr_percent': 100 * item['misses'] / len(visited),
                         'average_jerk': float(np.mean(item['jerk']))}
    return results, videos


def relative_change(current, baseline):
    # The exactly straight CV forecast has zero theoretical jerk; finite
    # precision can leave tiny residuals that make a percentage meaningless.
    return None if abs(baseline) < 1e-9 else 100 * (current - baseline) / baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tau', type=float, default=1.0, help='FDE miss threshold, scene units')
    parser.add_argument('--iou', type=float, default=.5, help='GT/track IoU threshold')
    parser.add_argument('--output-dir', type=Path, help='New output directory; default creates a timestamped directory')
    args = parser.parse_args()
    results, videos = calculate(args.tau, args.iou)
    changes = {metric: relative_change(results['ekf'][metric], results['linear'][metric])
               for metric in ('mr_percent', 'average_jerk')}
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    out = args.output_dir or ROOT / 'runs/evaluation' / f'additional_metrics_{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'trajectory.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['method', 'windows', 'misses', 'tau_scene_units', 'mr_percent', 'average_jerk_scene_units_per_s3', 'mr_change_vs_linear_percent', 'jerk_change_vs_linear_percent'])
        writer.writeheader()
        for method in ('linear', 'ekf'):
            r = results[method]
            writer.writerow(dict(method=method, windows=r['windows'], misses=r['misses'], tau_scene_units=args.tau,
                                 mr_percent=r['mr_percent'], average_jerk_scene_units_per_s3=r['average_jerk'],
                                 mr_change_vs_linear_percent=changes['mr_percent'] if method == 'ekf' else '',
                                 jerk_change_vs_linear_percent=changes['average_jerk'] if method == 'ekf' else ''))
    with (out / 'tracking_per_video.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['video', 'frames', 'fps', 'gt_unique_ids', 'gt_person_frames', 'idsw'])
        writer.writeheader(); writer.writerows(videos)
    total = {k: sum(v[k] for v in videos) for k in ('frames', 'gt_unique_ids', 'gt_person_frames', 'idsw')}
    with (out / 'tracking.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['tracker', 'videos', *total, 'iou_threshold', 'scope'])
        writer.writeheader()
        writer.writerow(dict(tracker='YOLO26s + DeepSORT', videos=len(videos), **total,
                             iou_threshold=args.iou, scope='confirmed detection-updated exported tracks only'))
    info = {'tau_scene_units': args.tau, 'iou_threshold': args.iou, 'trajectory': results,
            'ekf_change_vs_linear_percent': changes,
            'change_note': 'Relative change is undefined when the Linear baseline magnitude is below 1e-9; straight-line CV has zero theoretical jerk and any residual is floating-point error.',
            'tracking': {'videos': len(videos), **total},
            'id_switch_protocol': 'Per video, one-to-one IoU matching on confirmed detection-updated exported tracks only; maximize valid matches then IoU. For each GT, compare to its last matched track ID, retaining history across unmatched/missing frames; reset history per video. GT unique IDs are summed per video.',
            'limitation': 'Exports omit unconfirmed tracks and confirmed tracks not updated by a detection, so this is observed-track IDSW, not an all-track MOT benchmark IDSW.',
            'jerk_protocol': 'Mean of norms of third finite differences of each 12-point prediction times actual FPS cubed, then mean across windows; no smoothing/interpolation.',
            'sources': {'manifest': str(MANIFEST), 'windows': str(BASE / 'final/windows.json'), 'exports': str(BASE / 'exports')}}
    (out / 'protocol.json').write_text(json.dumps(info, indent=2) + '\n')
    print('Trajectory Prediction Performance')
    print('| Method | MR (%) ↓ | Average Jerk (scene units/s³) ↓ |')
    print('| ------ | -------: | -------------------------------: |')
    for name, label in [('linear', 'Linear'), ('ekf', 'EKF')]:
        r = results[name]
        print(f"| {label} | {r['mr_percent']:.4f} | {r['average_jerk']:.6g} |")
    for key, label in [('mr_percent', 'MR'), ('average_jerk', 'Average Jerk')]:
        change = changes[key]
        print(f'{label} change vs Linear: ' + (f'{change:+.2f}%' if change is not None else 'undefined (Linear baseline is approximately zero)'))
    print(f"Threshold tau={args.tau:g} scene units; windows={results['ekf']['windows']}")
    print('Tracking Performance (confirmed detection-updated tracks only)')
    print('| Tracker | IDSW ↓ |')
    print('| ------- | -----: |')
    print(f"| YOLO26s + DeepSORT | {total['idsw']} |")
    print(f"Videos={len(videos)}; frames={total['frames']}; GT IDs summed per video={total['gt_unique_ids']}; GT person-frames={total['gt_person_frames']}; IoU={args.iou:g}")
    print('Full protocol and scope: protocol.json')
    print(f'Saved: {out}')


if __name__ == '__main__':
    main()
