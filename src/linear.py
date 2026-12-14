"""Independent least-squares constant-velocity forecasts from tracked positions."""

from collections import deque

import numpy as np


OBSERVATIONS = 9


def linear_forecast(samples, frame_idx):
    """Legacy evaluation baseline: last nine real times, last-point anchor."""
    samples = list(samples)[-OBSERVATIONS:]
    times = np.array([frame for frame, _ in samples], dtype=float)
    positions = np.array([position for _, position in samples], dtype=float)
    centered = times - times.mean() if len(times) else times
    if len(times) < 2 or centered @ centered <= 0:
        return None
    velocity = centered @ (positions - positions.mean(axis=0)) / (centered @ centered)
    return positions[-1] + (frame_idx + np.arange(1, 13) - times[-1])[:, None] * velocity


class LinearHistory:
    def __init__(self, warmup_frames):
        self.samples = deque(maxlen=OBSERVATIONS)
        self.frame_idx = self.last_measurement_frame = -1
        self.initialized_at = None
        self.warmup_frames = warmup_frames
        self.x = np.zeros(2)

    def forecast_ready(self):
        return (self.initialized_at is not None
                and self.frame_idx - self.initialized_at + 1 >= self.warmup_frames)

    def predict_future(self):
        if not self.forecast_ready():
            return []
        positions = linear_forecast(self.samples, self.frame_idx)
        if positions is None or not np.isfinite(positions).all():
            raise ValueError('Invalid linear forecast')
        return [dict(frame_idx=self.frame_idx + offset, offset=offset,
                     predicted_position=position.tolist())
                for offset, position in enumerate(positions, 1)]

    def result(self, tid):
        return dict(frame_idx=self.frame_idx, track_id=int(tid),
                    estimated_px=float(self.x[0]), estimated_py=float(self.x[1]),
                    estimated_v=None, estimated_theta=None, estimated_omega=None,
                    initialized=self.initialized_at is not None,
                    has_measurement=self.frame_idx == self.last_measurement_frame)


class TrackLinears:
    """Nine actual observations, with the same initial border/gap policy as EKF.

    No EKF update, covariance or GT is used. A nine-frame preparation interval
    after collecting observations permits the existing EKF comparison protocol.
    Missing detections retain actual times/positions; deleted IDs lose history.
    """

    def __init__(self, warmup_frames=9, initialization_image_size=None,
                 initialization_border_margin=1., initialization_max_gap_frames=3):
        if int(warmup_frames) != warmup_frames or warmup_frames < 1:
            raise ValueError('Linear warmup frames must be a positive integer')
        if not np.isfinite(initialization_border_margin) or initialization_border_margin < 0:
            raise ValueError('Invalid initialization border margin')
        if (int(initialization_max_gap_frames) != initialization_max_gap_frames
                or initialization_max_gap_frames < 1):
            raise ValueError('Invalid initialization maximum frame gap')
        self.image_size = None
        if initialization_image_size is not None:
            size = np.asarray(initialization_image_size, dtype=float)
            if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 2*initialization_border_margin):
                raise ValueError('Invalid initialization image size')
            self.image_size = size
        self.margin = initialization_border_margin
        self.max_gap = initialization_max_gap_frames
        self.warmup_frames = int(warmup_frames)
        self.filters = {}
        self.last_frame = -1

    def _eligible(self, observation):
        if self.image_size is None:
            return True
        box = np.asarray(observation.get('bbox_tlwh'), dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= 0):
            raise ValueError('Linear initialization requires a finite positive-size box')
        x, y, width, height = box
        return (x > self.margin and y > self.margin
                and x + width < self.image_size[0] - self.margin
                and y + height < self.image_size[1] - self.margin)

    def step(self, frame_idx, observations, active_track_ids):
        if int(frame_idx) != frame_idx or frame_idx <= self.last_frame:
            raise ValueError('Linear frames must increase strictly')
        active, seen, measurements = set(active_track_ids), set(), []
        for observation in observations:
            tid = observation['track_id']
            position = np.asarray(observation['ground_position'], dtype=float)
            if (observation['frame_idx'] != frame_idx or tid not in active or tid in seen
                    or position.shape != (2,) or not np.isfinite(position).all()):
                raise ValueError('Invalid or duplicate linear observation/frame/track')
            seen.add(tid)
            measurements.append((tid, observation, position))
        self.last_frame = frame_idx
        self.filters = {tid: history for tid, history in self.filters.items() if tid in active}
        for history in self.filters.values():
            history.frame_idx = frame_idx
        for tid, observation, position in measurements:
            history = self.filters.get(tid)
            if (history is None or history.initialized_at is None) and not self._eligible(observation):
                continue
            if (self.image_size is not None and history is not None and history.initialized_at is None
                    and frame_idx - history.last_measurement_frame > self.max_gap):
                del self.filters[tid]
                history = None
            if history is None:
                history = self.filters[tid] = LinearHistory(self.warmup_frames)
            history.frame_idx = history.last_measurement_frame = frame_idx
            history.x = position.copy()
            history.samples.append((frame_idx, position.copy()))
            if history.initialized_at is None and len(history.samples) == OBSERVATIONS:
                history.initialized_at = frame_idx
        return [self.filters[tid].result(tid) for tid in sorted(self.filters)]
