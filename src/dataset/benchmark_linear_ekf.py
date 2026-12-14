"""Compare six EKF/linear metrics using independent, matched video runs."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.dataset.evaluate import processing_speed_summary, save_json
from src.dataset.estimate_r import ROOT
from src.ekf import DEFAULT_Q


def observation_digest(path):
    """Digest actual inputs AND GT associations, not file paths/header metadata."""
    digest = hashlib.sha256()
    with Path(path).open() as stream:
        header = json.loads(next(stream))
        if header.get('type') != 'deepsort_observations':
            raise ValueError('Expected a DeepSORT observations export')
        for frame, line in enumerate(stream):
            row = json.loads(line)
            if row['frame_idx'] != frame:
                raise ValueError('Nonconsecutive observation export')
            digest.update(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
            digest.update(b'\n')
    return digest.hexdigest()


def summarize_comparison(pairs, miss_threshold):
    if not np.isfinite(miss_threshold) or miss_threshold <= 0 or not pairs:
        raise ValueError('Need reports and a positive finite miss threshold')
    window_keys = ('start_frame_idx', 'end_frame_idx', 'track_id', 'gt_id', 'status')
    cohort = lambda r: [tuple(w[k] for k in window_keys) for w in r['windows']]
    initial = pairs[0]['ekf']
    accuracy = {name: [] for name in ('ekf', 'linear')}
    samples = {name: [] for name in accuracy}
    matched_counts = []
    reports = {name: [] for name in accuracy}
    for pair in pairs:
        ekf, linear = pair['ekf'], pair['linear']
        for name, report in pair.items():
            if (not report['complete_video'] or report['source_sha256'] != initial['source_sha256']
                    or report['configuration'] != initial['configuration']
                    or report['processed_frames'] != initial['processed_frames']
                    or report['horizon_frames'] != 12
                    or cohort(report) != cohort(initial)):
                raise ValueError('Source/configuration/completeness or evaluation cohorts differ')
            reports[name].append(report)
        a = [w for w in ekf['windows'] if w['status'] == 'evaluated']
        b = [w for w in linear['windows'] if w['status'] == 'evaluated']
        if not a:
            raise ValueError('No common complete-GT evaluation windows')
        for left, right in zip(a, b):
            if (not np.allclose(left['gt_ground'], right['gt_ground'], rtol=0, atol=1e-10)
                    or not np.allclose(left['linear_ground'], right['predicted_ground'], rtol=0, atol=1e-10)):
                raise ValueError('Linear forecast differs from the existing baseline or GT differs')
        for name, windows in (('ekf', a), ('linear', b)):
            values = np.array([[w[name]['ade'], w[name]['fde']] for w in windows])
            if accuracy[name] and not np.allclose(accuracy[name][0], values, rtol=0, atol=1e-10):
                raise ValueError('Forecast errors changed across repeats; comparison is not reproducible')
            accuracy[name].append(values)
        timed = {name: {r['frame_idx']: r for r in pair[name]['predictor_latency']['samples']}
                 for name in accuracy}
        matched = 0
        for frame in sorted(timed['ekf'].keys() & timed['linear'].keys()):
            left, right = timed['ekf'][frame], timed['linear'][frame]
            ids = left['forecast_ids']['ekf']
            if not ids or ids != right['forecast_ids']['linear']:
                continue
            if left['active_tracks'] != right['active_tracks']:
                raise ValueError('Active tracking workloads differ')
            for name in accuracy:
                samples[name].append(timed[name][frame]['elapsed_ms'][name])
            matched += 1
        if not matched:
            raise ValueError('No nonempty, equal-ID latency workload after warmup')
        matched_counts.append(matched)
    methods = {}
    for name in accuracy:
        values = accuracy[name][0]  # Do not multiply accuracy sample count by repeat count.
        times = np.asarray(samples[name], dtype=float)
        methods[name] = dict(
            ade=float(values[:, 0].mean()), fde=float(values[:, 1].mean()),
            processing_fps=processing_speed_summary(reports[name])['processing_fps'],
            mean_prediction_ms=float(times.mean()), p95_prediction_ms=float(np.percentile(times, 95)),
            miss_rate_percent=float(100*np.mean(values[:, 1] > miss_threshold)),
            prediction_timing_samples=len(times), evaluated_windows=len(values), device='cpu',
            per_run_processing_fps=[r['processing_speed']['processing_fps'] for r in reports[name]],
        )
    return dict(
        schema=1, source=initial['source'], source_sha256=initial['source_sha256'],
        repeats=len(pairs), horizon_frames=12, horizon_seconds=initial['horizon_seconds'],
        units='scene units; not confirmed metres', miss_threshold=float(miss_threshold),
        miss_rule='FDE strictly greater than miss_threshold; percentage of common evaluated windows',
        methods=methods, matched_latency_frames_per_repeat=matched_counts,
        timing_scope='manager.step + collect_forecasts for all active IDs, excluding detection/tracking/evaluation/drawing/logging/IO',
        timing_matching='after warmup, same frame, exactly the same nonempty forecast ID set and active track count',
        timing_units='milliseconds per video frame for all active IDs, not per person',
        processing_fps_scope=initial['processing_speed']['scope'],
        processing_fps_note='independent full video runs; native readiness/forecast counts may differ; common evaluation starts; headless, no video save; STATE logs and observation exports included',
        accuracy_cohort='same start frames, track IDs, locked GT IDs and complete 12-frame targets; no error trimming; repeat count does not increase accuracy N',
        accuracy_note='linear predictions checked against the existing EKF evaluation baseline; input/association export digests verified by runner',
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--miss-threshold', type=float, required=True,
                        help='Allowed final distance in scene units; choose before test evaluation')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--device', default='0', help='YOLO device; both predictors use CPU')
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--model', type=Path, default=ROOT/'weights/yolo26s.pt')
    parser.add_argument('--mars-model', type=Path, default=ROOT/'weights/mars-small128.pb')
    parser.add_argument('--r-calibration', type=Path)
    parser.add_argument('--ekf-q', type=float, nargs=5, default=DEFAULT_Q)
    parser.add_argument('--ekf-forecast-mode', choices=('legacy', 'damped', 'adaptive'), default='adaptive')
    parser.add_argument('--ekf-motion-reacquisition', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--pipeline-detection', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--log-state', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--draw-uncertainty', action='store_true')
    parser.add_argument('--latency-warmup-frames', type=int, default=50)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.latency_warmup_frames < 0:
        parser.error('Need positive repeats and nonnegative warmup frames')
    if not np.isfinite(args.miss_threshold) or args.miss_threshold <= 0:
        parser.error('--miss-threshold must be positive and finite')
    return args


def run(args):
    source = args.source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    directory = args.output_dir or ROOT/'runs/benchmark'/f'linear_ekf_{stamp}'
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    pairs, expected_input = [], None
    reference = directory/'ekf_01.json'
    for repeat in range(1, args.repeats + 1):
        pair = {}
        for method in (('ekf', 'linear') if repeat % 2 else ('linear', 'ekf')):
            tag = f'{method}_{repeat:02d}'
            output = directory/f'{tag}.json'
            observations = directory/f'{tag}.jsonl'
            command = [sys.executable, '-B', '-m', 'src.dataset.track',
                       '--source', str(source), '--predictor', method, '--device', args.device,
                       '--imgsz', str(args.imgsz), '--model', str(args.model.resolve()),
                       '--mars-model', str(args.mars_model.resolve()),
                       '--no-display', '--no-save', '--evaluate', '--measure-predictor-latency',
                       '--latency-warmup-frames', str(args.latency_warmup_frames),
                       '--evaluation-output', str(output), '--observations-output', str(observations)]
            command += ['--pipeline-detection' if args.pipeline_detection else '--no-pipeline-detection']
            command += ['--log-state' if args.log_state else '--no-log-state']
            if args.draw_uncertainty:
                command += ['--draw-uncertainty']
            if method == 'ekf':
                command += ['--ekf-forecast-mode', args.ekf_forecast_mode]
                command += ['--ekf-motion-reacquisition' if args.ekf_motion_reacquisition else '--no-ekf-motion-reacquisition']
                command += ['--ekf-q', *map(str, args.ekf_q)]
                if args.r_calibration is not None:
                    command += ['--r-calibration', str(args.r_calibration.resolve())]
            else:
                command += ['--evaluation-reference', str(reference)]
            print(f'[{repeat}/{args.repeats}] {method.upper()} (CPU) ...', flush=True)
            with (directory/f'{tag}.log').open('x') as log:
                try:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                except subprocess.CalledProcessError as error:
                    raise RuntimeError(f'{method} failed; inspect {directory / (tag + ".log")}') from error
            pair[method] = json.loads(output.read_text())
            digest = observation_digest(observations)
            if expected_input is None:
                expected_input = digest
            if digest != expected_input:
                raise ValueError(f'DeepSORT inputs/GT associations changed in {tag}; do not compare these runs')
        pairs.append(pair)
    summary = summarize_comparison(pairs, args.miss_threshold)
    summary['ekf_forecast_mode'] = args.ekf_forecast_mode
    summary['ekf_motion_reacquisition'] = args.ekf_motion_reacquisition
    summary['pipeline_detection'] = args.pipeline_detection
    summary['state_logging_enabled'] = args.log_state
    summary['uncertainty_overlay_enabled'] = args.draw_uncertainty
    summary['observations_sha256'] = expected_input
    summary['latency_warmup_frames'] = args.latency_warmup_frames
    summary['reports'] = [str(p) for p in sorted(directory.glob('*.json'))]
    save_json(directory/'summary.json', summary)
    print('\nMethod       ADE       FDE       FPS    Mean ms     P95 ms    MR (%)')
    for name, m in summary['methods'].items():
        print(f"{name.upper():<9} {m['ade']:9.4f} {m['fde']:9.4f} {m['processing_fps']:9.2f} "
              f"{m['mean_prediction_ms']:10.4f} {m['p95_prediction_ms']:10.4f} {m['miss_rate_percent']:9.2f}")
    print(f"MR threshold: {args.miss_threshold:g} scene units; FDE > threshold. CPU predictors.")
    print(f"Saved: {directory/'summary.json'}")
    return summary


if __name__ == '__main__':
    run(parse_args())
