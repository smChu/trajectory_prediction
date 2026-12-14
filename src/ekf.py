"""Independent EKFs with legacy frame time or explicit monotonic seconds.

State: [px, py, speed, heading, angular_speed]. Positions use the unchanged
VIRAT scene units; speed is scene units/frame and angular speed rad/frame.
Only the last nine actual observations are retained for initialization.
With timestamp_s supplied, positions can instead be pixels, speeds pixels/s,
and Q is a diagonal process-noise rate per second. Legacy defaults are unchanged.
"""

from collections import deque

import numpy as np

from src.forecast_motion import (TURN_HALF_LIFE_FRAMES, TURN_HALF_LIFE_SECONDS,
                                 REACQUISITION_CONFIRMATIONS, damped_transition, prepare_forecast)


# Original fixed baseline, restored at the user's request.
DEFAULT_Q = (1e-3, 1e-3, 1e-4, 1e-4, 1e-5)
INITIALIZATION_OBSERVATIONS = 9
OBSERVATION_MATRIX = np.eye(2, 5)


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def transition(state, dt=1.0):
    px, py, speed, heading, angular_speed = state
    return np.array([
        px + speed * dt * np.cos(heading),
        py + speed * dt * np.sin(heading),
        speed, wrap_angle(heading + angular_speed * dt), angular_speed,
    ], dtype=np.float64)


def transition_jacobian(state, dt=1.0):
    speed, heading = state[2:4]
    return np.array([
        [1, 0, dt * np.cos(heading), -speed * dt * np.sin(heading), 0],
        [0, 1, dt * np.sin(heading), speed * dt * np.cos(heading), 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, dt],
        [0, 0, 0, 0, 1],
    ], dtype=np.float64)


def diagonal(values, size, name, allow_zero=False):
    values = np.asarray(values, dtype=np.float64)
    if (values.shape != (size,) or not np.isfinite(values).all()
            or np.any(values < 0 if allow_zero else values <= 0)):
        raise ValueError(f"{name} needs {size} finite {'nonnegative' if allow_zero else 'positive'} variances")
    return np.diag(values)


class PedestrianEKF:
    """Nine measured positions bootstrap motion; nine-frame warmup is separate.

    A stationary heading/angular speed is unobservable from positions. Its zero
    placeholder is marked unknown and retains large P0 uncertainty. When real
    motion first makes that component observable, rebootstrap conservatively
    from measured differences, never from predicted or GT positions.
    """

    def __init__(self, position, frame_idx, r, q=DEFAULT_Q, p0=None,
                 warmup_frames=9, min_speed=0.01, *, timestamp_s=None,
                 warmup_seconds=0.2, forecast_mode="legacy", bbox_tlwh=None,
                 motion_reacquisition=False):
        if forecast_mode not in ("legacy", "damped", "adaptive"):
            raise ValueError("forecast_mode must be legacy, damped, or adaptive")
        self.forecast_mode = forecast_mode
        self.motion_reacquisition = bool(motion_reacquisition)
        self.motion_reacquisition_count = 0
        self.last_motion_reacquisition = None
        self._reacquisition_evidence = None
        self._reacquisition_confirmations = 0
        self.R = diagonal(r, 2, "R")
        self.Q = diagonal(q, 5, "Q", allow_zero=True)
        self.P0 = diagonal(
            p0 if p0 is not None else [*np.diag(self.R), 1.0, np.pi**2, 0.25],
            5, "P0",
        )
        if warmup_frames < 1 or not np.isfinite(min_speed) or min_speed <= 0:
            raise ValueError("warmup_frames and min_speed must be positive")
        self.warmup_frames = int(warmup_frames)
        self.min_speed = float(min_speed)
        if timestamp_s is not None and not np.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")
        if not np.isfinite(warmup_seconds) or warmup_seconds < 0:
            raise ValueError("warmup_seconds must be finite and nonnegative")
        self.timestamp_s = float(timestamp_s) if timestamp_s is not None else None
        self.warmup_seconds = float(warmup_seconds)
        self.initialized_at_s = None
        self.last_measurement_timestamp_s = self.timestamp_s
        self.x = np.zeros(5, dtype=np.float64)
        self.x[:2] = self._position(position)
        self.P = self.P0.copy()
        self.frame_idx = int(frame_idx)
        self.last_measurement_frame = int(frame_idx)
        sample_time = self.timestamp_s if self.timestamp_s is not None else int(frame_idx)
        self.samples = deque([(sample_time, self.x[:2].copy())],
                             maxlen=INITIALIZATION_OBSERVATIONS)
        self.box_samples = deque(maxlen=INITIALIZATION_OBSERVATIONS)
        if bbox_tlwh is not None:
            self.box_samples.append((sample_time, self._box(bbox_tlwh)))
        self.initialized_at = None
        self.heading_observed = False
        self.angular_speed_observed = False

    @staticmethod
    def _box(box):
        box = np.asarray(box, dtype=np.float64)
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= 0):
            raise ValueError("Bounding box must be finite with positive width and height")
        return box.copy()

    @staticmethod
    def _position(position):
        position = np.asarray(position, dtype=np.float64)
        if position.shape != (2,) or not np.isfinite(position).all():
            raise ValueError("Measurement must be a finite 2D position (px, py)")
        return position

    def _propagate_seconds(self, state, covariance, elapsed, forecast_half_life=None):
        # Bound Euler integration steps; Q is a rate, not one fixed covariance
        # per camera frame. Subdivision does not multiply the noise budget.
        steps = max(1, int(np.ceil(elapsed / 0.05)))
        dt = elapsed / steps
        for _ in range(steps):
            if forecast_half_life is None:
                jacobian = transition_jacobian(state, dt)
                state = transition(state, dt)
            else:
                state, jacobian = damped_transition(state, dt, forecast_half_life)
            covariance = jacobian @ covariance @ jacobian.T + self.Q * dt
            covariance = (covariance + covariance.T) / 2
        return state, covariance

    def predict_to(self, frame_idx, timestamp_s=None):
        if int(frame_idx) != frame_idx or frame_idx <= self.frame_idx:
            raise ValueError("EKF frames must increase strictly")
        if self.timestamp_s is not None:
            if timestamp_s is None or not np.isfinite(timestamp_s) or timestamp_s <= self.timestamp_s:
                raise ValueError("EKF timestamps must increase strictly")
            self.x, self.P = self._propagate_seconds(self.x, self.P, timestamp_s - self.timestamp_s)
            self.timestamp_s = float(timestamp_s)
            self.frame_idx = int(frame_idx)
            return
        if timestamp_s is not None:
            raise ValueError("Frame-time EKF cannot switch clocks; supply timestamp_s at construction")
        # Repeat the proposal's one-frame Euler step, including one Q per step.
        # This also handles skipped frames without undercounting process noise.
        for _ in range(int(frame_idx) - self.frame_idx):
            jacobian = transition_jacobian(self.x)
            self.x = transition(self.x)
            self.P = jacobian @ self.P @ jacobian.T + self.Q
            self.P = (self.P + self.P.T) / 2
        self.frame_idx = int(frame_idx)

    def _bootstrap(self):
        samples = list(self.samples)
        velocities, center_frames = [], []
        # The center observation is shared: positions 1..5 and 5..9. Fit
        # position against actual observation times in each group to reduce box
        # jitter; missing frames are never interpolated into measurements.
        for group in (samples[:5], samples[4:]):
            frames = np.array([frame for frame, _ in group], dtype=float)
            positions = np.array([position for _, position in group])
            centered_frames = frames - frames.mean()
            centered_positions = positions - positions.mean(axis=0)
            velocities.append(centered_frames @ centered_positions / (centered_frames @ centered_frames))
            center_frames.append(float(frames.mean()))
        speeds = [float(np.linalg.norm(v)) for v in velocities]
        moving = [speed >= self.min_speed for speed in speeds]
        headings = [float(np.arctan2(v[1], v[0])) if is_moving else 0.0
                    for v, is_moving in zip(velocities, moving)]
        heading_known = moving[1]
        omega_known = all(moving)
        if (self.initialized_at is not None
                and not (heading_known and not self.heading_observed)
                and not (omega_known and not self.angular_speed_observed)):
            return False
        # Headings describe their fitted segments, so use the difference of
        # the segment-center frames, rather than assuming a one-frame gap.
        omega = wrap_angle(headings[1] - headings[0]) / (center_frames[1] - center_frames[0]) if omega_known else 0.0
        heading = headings[1]
        if self.timestamp_s is not None and omega_known:
            heading = wrap_angle(heading + omega * (self.timestamp_s - center_frames[1]))
        self.x = np.array([*samples[-1][1], speeds[1] if moving[1] else 0.0, heading, omega])
        self.P = self.P0.copy()
        self.heading_observed = heading_known
        self.angular_speed_observed = omega_known
        self.initialized_at = self.frame_idx
        self.initialized_at_s = self.timestamp_s
        return True

    def update(self, position, bbox_tlwh=None):
        position = self._position(position)
        box = self._box(bbox_tlwh) if bbox_tlwh is not None else None
        if self.last_measurement_frame == self.frame_idx:
            raise ValueError("Duplicate observation for this frame")
        if self.frame_idx-self.last_measurement_frame != 1:
            self._reacquisition_evidence = None
            self._reacquisition_confirmations = 0
        self.last_measurement_frame = self.frame_idx
        self.last_measurement_timestamp_s = self.timestamp_s
        sample_time = self.timestamp_s if self.timestamp_s is not None else self.frame_idx
        self.samples.append((sample_time, position.copy()))
        if box is not None:
            self.box_samples.append((sample_time, box))
        if len(self.samples) < INITIALIZATION_OBSERVATIONS:
            # Position is measured; motion waits for nine actual observations.
            self.x[:2] = position
            self.P = self.P0.copy()
            return
        if self._bootstrap():
            return
        h = OBSERVATION_MATRIX
        innovation = position - h @ self.x
        s = h @ self.P @ h.T + self.R
        gain = np.linalg.solve(s, h @ self.P).T
        self.x += gain @ innovation
        residual = np.eye(5) - gain @ h
        self.P = residual @ self.P @ residual.T + gain @ self.R @ gain.T
        # Canonical nonnegative speed represents the same physical velocity.
        if self.x[2] < 0:
            self.x[2] *= -1
            self.x[3] += np.pi
            sign = np.diag([1, 1, -1, 1, 1])
            self.P = sign @ self.P @ sign
        self.x[3] = wrap_angle(self.x[3])
        self.P = (self.P + self.P.T) / 2
        if self.motion_reacquisition:
            self._reacquire_motion()
        if not np.isfinite(self.x).all() or not np.isfinite(self.P).all():
            raise FloatingPointError("Non-finite EKF state or covariance")

    def _reacquire_motion(self):
        """Repair a stalled posterior only after consecutive measured evidence."""
        now = self.timestamp_s if self.timestamp_s is not None else self.frame_idx
        state, covariance, context = prepare_forecast(
            self.x, self.P, list(self.samples), list(self.box_samples),
            self.R, self.min_speed, now, reacquire=True)
        if not context["recovery_axes"]:
            self._reacquisition_evidence = None
            self._reacquisition_confirmations = 0
            return
        evidence = tuple((axis, int(np.sign(context["recent_velocity"][axis])))
                         for axis in context["recovery_axes"])
        self._reacquisition_confirmations = (self._reacquisition_confirmations+1
                                           if evidence == self._reacquisition_evidence else 1)
        self._reacquisition_evidence = evidence
        if self._reacquisition_confirmations < REACQUISITION_CONFIRMATIONS:
            return
        self.x, self.P = state, covariance
        self.heading_observed = True
        # Zero is a straight-motion prior, not a measured angular velocity.
        # Preserve the existing observability flag to avoid re-running bootstrap.
        self.motion_reacquisition_count += 1
        self.last_motion_reacquisition = dict(context, frame_idx=self.frame_idx)
        self._reacquisition_evidence = None
        self._reacquisition_confirmations = 0

    def forecast_initial_state(self):
        """Copies for prediction and an explanation; recursive state is untouched."""
        state, covariance = self.x.copy(), self.P.copy()
        info = dict(reason=self.forecast_mode, recovery_axes=[])
        if self.forecast_mode == "adaptive":
            now = self.timestamp_s if self.timestamp_s is not None else self.frame_idx
            state, covariance, info = prepare_forecast(
                state, covariance, list(self.samples), list(self.box_samples),
                self.R, self.min_speed, now)
        if (self.last_motion_reacquisition is not None
                and self.last_motion_reacquisition["frame_idx"] == self.frame_idx
                and not info["recovery_axes"]):
            info = {**info, "reason": "motion_reacquisition",
                    "recovery_axes": self.last_motion_reacquisition["recovery_axes"]}
        return state, covariance, info

    def predict_future(self):
        """Return k+1 .. k+12 from copies, without updates or live mutations.

        Reuse the existing elapsed-frame warmup condition. This condition is a
        preparation flag, not evidence of convergence or calibrated coverage.
        Results are retained by the caller for the current frame only.
        """
        if self.timestamp_s is not None:
            raise ValueError("Use predict_future_seconds for a seconds-based EKF")
        if not self.forecast_ready():
            return []
        state, covariance, context = self.forecast_initial_state()
        damp_turn = self.forecast_mode == "damped"
        if not np.isfinite(state).all() or not np.isfinite(covariance).all():
            raise ValueError("Non-finite current state/covariance for forecast")
        scale = max(np.max(np.abs(covariance)), np.finfo(float).tiny)
        if np.max(np.abs(covariance - covariance.T)) > 64 * np.finfo(float).eps * scale:
            raise ValueError("Asymmetric current covariance for forecast")
        eigenvalues = np.linalg.eigvalsh(covariance)
        tolerance = 64 * np.finfo(float).eps * max(np.max(np.abs(eigenvalues)), np.finfo(float).tiny)
        if eigenvalues[0] < -tolerance:
            raise ValueError(f"Non-PSD current covariance for forecast: {eigenvalues[0]}")
        predictions = []
        for offset in range(1, 13):
            if damp_turn:
                state, jacobian = damped_transition(state, 1.0, TURN_HALF_LIFE_FRAMES)
            else:
                jacobian = transition_jacobian(state)
                state = transition(state)
            covariance = jacobian @ covariance @ jacobian.T + self.Q
            covariance = (covariance + covariance.T) / 2
            if not np.isfinite(state).all() or not np.isfinite(covariance).all():
                raise ValueError(f"Non-finite forecast at +{offset} frames")
            eigenvalues = np.linalg.eigvalsh(covariance)
            tolerance = 64 * np.finfo(float).eps * max(np.max(np.abs(eigenvalues)), np.finfo(float).tiny)
            if eigenvalues[0] < -tolerance:
                raise ValueError(f"Non-PSD forecast covariance at +{offset}: {eigenvalues[0]}")
            predictions.append({
                "frame_idx": self.frame_idx + offset, "offset": offset,
                "predicted_state": state.tolist(),
                "predicted_covariance": covariance.tolist(),
                "predicted_position": state[:2].tolist(),
                "forecast_mode": self.forecast_mode, "forecast_reason": context["reason"],
                "recovery_axes": context["recovery_axes"],
                "forecast_origin": context.get("forecast_origin", self.x[:2].tolist()),
            })
        return predictions

    def forecast_ready(self):
        if self.initialized_at is None:
            return False
        if self.timestamp_s is not None:
            return self.timestamp_s - self.initialized_at_s + 1e-12 >= self.warmup_seconds
        return self.frame_idx - self.initialized_at + 1 >= self.warmup_frames

    def predict_future_seconds(self, horizon_seconds=0.5, step_seconds=0.05):
        """Predict from copies at real future times, including the exact horizon."""
        if self.timestamp_s is None:
            raise ValueError("Seconds-based forecasts require timestamp_s at construction")
        if (not np.isfinite(horizon_seconds) or horizon_seconds <= 0
                or not np.isfinite(step_seconds) or step_seconds <= 0):
            raise ValueError("Forecast horizon and step must be finite and positive")
        if not self.forecast_ready():
            return []
        state, covariance, context = self.forecast_initial_state()
        half_life = TURN_HALF_LIFE_SECONDS if self.forecast_mode == "damped" else None
        predictions = []
        previous = 0.0
        for index in range(1, int(np.ceil(horizon_seconds / step_seconds)) + 1):
            offset = min(index * step_seconds, horizon_seconds)
            if offset <= previous:
                continue
            state, covariance = self._propagate_seconds(state, covariance, offset - previous, half_life)
            if not np.isfinite(state).all() or not np.isfinite(covariance).all():
                raise FloatingPointError("Non-finite seconds-based forecast")
            predictions.append({
                "timestamp_s": self.timestamp_s + offset, "offset_seconds": offset,
                "predicted_state": state.tolist(),
                "predicted_covariance": covariance.tolist(),
                "predicted_position": state[:2].tolist(),
                "forecast_mode": self.forecast_mode, "forecast_reason": context["reason"],
                "recovery_axes": context["recovery_axes"],
                "forecast_origin": context.get("forecast_origin", self.x[:2].tolist()),
            })
            previous = offset
        return predictions

    def result(self, track_id):
        initialized = self.initialized_at is not None
        elapsed = self.frame_idx - self.initialized_at + 1 if initialized else 0
        result = {
            "frame_idx": self.frame_idx, "track_id": int(track_id),
            "estimated_px": float(self.x[0]), "estimated_py": float(self.x[1]),
            "estimated_v": float(self.x[2]) if initialized else None,
            "estimated_theta": float(self.x[3]) if self.heading_observed else None,
            "estimated_omega": float(self.x[4]) if self.angular_speed_observed else None,
            "P": self.P.tolist(), "initialized": initialized,
            "has_measurement": self.last_measurement_frame == self.frame_idx,
            "last_measurement_frame": self.last_measurement_frame,
            "initialization_observations": len(self.samples),
            "warmup_elapsed_frames": elapsed,
            "warmup_complete": self.forecast_ready(),
            "forecast_mode": self.forecast_mode,
            "motion_reacquisition": self.motion_reacquisition,
            "motion_reacquisition_count": self.motion_reacquisition_count,
            "last_motion_reacquisition": self.last_motion_reacquisition,
        }
        if self.timestamp_s is not None:
            result.update({
                "timestamp_s": self.timestamp_s,
                "last_measurement_timestamp_s": self.last_measurement_timestamp_s,
                "warmup_elapsed_seconds": self.timestamp_s - self.initialized_at_s if initialized else 0.0,
            })
        return result


class TrackEKFs:
    """Own EKFs by DeepSORT ID, optionally screening initial border boxes.

    The image-space check only controls which real observations bootstrap a
    VIRAT filter. Established filters can reacquire severely stalled motion
    after consecutive measured evidence; disable it to restore prior updates.
    """

    def __init__(self, r, q=DEFAULT_Q, p0=None, warmup_frames=9, min_speed=0.01,
                 initialization_image_size=None, initialization_border_margin=1.0,
                 initialization_max_gap_frames=3, forecast_mode="adaptive",
                 motion_reacquisition=True):
        self.options = dict(r=r, q=q, p0=p0, warmup_frames=warmup_frames, min_speed=min_speed,
                            forecast_mode=forecast_mode, motion_reacquisition=motion_reacquisition)
        # Validate settings before opening a video, even if it has no people.
        PedestrianEKF((0, 0), 0, **self.options)
        self.filters = {}
        self.last_frame = -1
        self.initialization_image_size = None
        if not np.isfinite(initialization_border_margin) or initialization_border_margin < 0:
            raise ValueError("Initialization border margin must be finite and nonnegative")
        self.initialization_border_margin = float(initialization_border_margin)
        if (not np.isfinite(initialization_max_gap_frames) or initialization_max_gap_frames < 1
                or int(initialization_max_gap_frames) != initialization_max_gap_frames):
            raise ValueError("Initialization maximum frame gap must be a positive integer")
        self.initialization_max_gap_frames = int(initialization_max_gap_frames)
        if initialization_image_size is not None:
            size = np.asarray(initialization_image_size, dtype=float)
            if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 2 * initialization_border_margin):
                raise ValueError("Initialization image dimensions must exceed twice the border margin")
            self.initialization_image_size = tuple(size)
        self.initialization_skipped_ids = []
        self.initialization_reset_ids = []

    def _initialization_eligible(self, observation):
        if self.initialization_image_size is None:
            return True
        box = np.asarray(observation.get("bbox_tlwh"), dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= 0):
            raise ValueError("Border-aware initialization requires a finite positive-size bbox_tlwh")
        x, y, width, height = box
        image_width, image_height = self.initialization_image_size
        margin = self.initialization_border_margin
        return (x > margin and y > margin and x + width < image_width - margin
                and y + height < image_height - margin)

    def step(self, frame_idx, observations, active_track_ids):
        if frame_idx <= self.last_frame:
            raise ValueError("Frames must increase strictly")
        self.last_frame = frame_idx
        active = set(active_track_ids)
        self.filters = {tid: ekf for tid, ekf in self.filters.items() if tid in active}
        measurements = {}
        seen = set()
        self.initialization_skipped_ids = []
        self.initialization_reset_ids = []
        for observation in observations:
            tid = observation["track_id"]
            if observation["frame_idx"] != frame_idx or tid not in active or tid in seen:
                raise ValueError("Observation frame/track mismatch or duplicate")
            seen.add(tid)
            ekf = self.filters.get(tid)
            if (ekf is None or ekf.initialized_at is None) and not self._initialization_eligible(observation):
                self.initialization_skipped_ids.append(int(tid))
                continue
            if (self.initialization_image_size is not None and ekf is not None
                    and ekf.initialized_at is None
                    and frame_idx - ekf.last_measurement_frame > self.initialization_max_gap_frames):
                # A motion estimate should describe a recent local interval,
                # not nine accepted points scattered across a long entrance
                # or occlusion. Restart only the pending EKF, never DeepSORT.
                del self.filters[tid]
                self.initialization_reset_ids.append(int(tid))
            measurements[tid] = observation
        for tid, ekf in self.filters.items():
            ekf.predict_to(frame_idx)
            if tid in measurements:
                observation = measurements[tid]
                ekf.update(observation["ground_position"], bbox_tlwh=observation.get("bbox_tlwh"))
        for tid, observation in measurements.items():
            if tid not in self.filters:
                self.filters[tid] = PedestrianEKF(observation["ground_position"], frame_idx,
                                                 bbox_tlwh=observation.get("bbox_tlwh"), **self.options)
        return [self.filters[tid].result(tid) for tid in sorted(self.filters)]
