"""Past-observation motion checks; no GT input or Q/R adjustment."""

import numpy as np


TURN_HALF_LIFE_FRAMES = 6.0
TURN_HALF_LIFE_SECONDS = 0.25
MOTION_SIGNAL_RATIO = 3.0
BOX_DIRECTION_COSINE = 0.8
BOX_TOP_SPEED_RATIO = 0.5
STALLED_SPEED_RATIO = 0.5
REACQUISITION_CONFIRMATIONS = 3
REACQUISITION_SPEED_RATIO = 0.25
REACQUISITION_NOISE_RATIO = 1.0


def forecast_configuration(mode, motion_reacquisition=False):
    """Record the policy separately from detector/tracker and Q calibration."""
    return dict(version=2 if motion_reacquisition else 1, mode=mode, turn_half_life_frames=TURN_HALF_LIFE_FRAMES,
                turn_half_life_seconds=TURN_HALF_LIFE_SECONDS,
                motion_signal_ratio=MOTION_SIGNAL_RATIO, stalled_speed_ratio=STALLED_SPEED_RATIO,
                box_direction_cosine=BOX_DIRECTION_COSINE, box_top_speed_ratio=BOX_TOP_SPEED_RATIO,
                tracking_update="confirmed motion reacquisition" if motion_reacquisition else "unchanged",
                scope="recursive recovery and future copies" if motion_reacquisition else "future copies only",
                motion_reacquisition=motion_reacquisition,
                reacquisition_confirmations=REACQUISITION_CONFIRMATIONS if motion_reacquisition else 0,
                reacquisition_speed_ratio=REACQUISITION_SPEED_RATIO if motion_reacquisition else None,
                reacquisition_noise_ratio=REACQUISITION_NOISE_RATIO if motion_reacquisition else None,
                damping_enabled=mode == "damped", recovery_enabled=mode == "adaptive")


def damped_transition(state, dt, half_life):
    """Euler position step with an exactly integrated, exponentially fading turn."""
    rate = np.log(2.0) / half_life
    decay = np.exp(-rate * dt)
    angle_time = -np.expm1(-rate * dt) / rate
    px, py, speed, heading, omega = state
    result = np.array([px + speed * dt * np.cos(heading),
                       py + speed * dt * np.sin(heading), speed,
                       (heading + omega * angle_time + np.pi) % (2*np.pi) - np.pi,
                       omega * decay])
    jacobian = np.array([
        [1, 0, dt*np.cos(heading), -speed*dt*np.sin(heading), 0],
        [0, 1, dt*np.sin(heading), speed*dt*np.cos(heading), 0],
        [0, 0, 1, 0, 0], [0, 0, 0, 1, angle_time], [0, 0, 0, 0, decay],
    ], dtype=float)
    return result, jacobian


def prepare_forecast(state, covariance, samples, boxes, measurement_r, min_speed, now,
                     *, reacquire=False):
    """Recover lagging axes only when two measured motion segments agree.

    Box top/bottom motion must agree as well: box-height jitter, especially
    after homography, is not sufficient evidence of physical movement.
    Returned state/covariance are copies. With reacquire=True, additionally
    accept near-zero/same-direction underspeed, require motion and position lag
    exceeding the measurement-noise scale. The caller must confirm
    this evidence across updates before installing the returned posterior.
    Thresholds are heuristics, not calibrated statistical confidence levels.
    """
    state, covariance = state.copy(), covariance.copy()
    info = dict(recovery_axes=[], reason="insufficient_history")
    if len(samples) != 9 or len(boxes) != 9:
        return state, covariance, info
    times = np.array([t for t, _ in samples], dtype=float)
    if times[-1] != now or not np.array_equal(times, [t for t, _ in boxes]):
        info["reason"] = "stale_or_unaligned_history"
        return state, covariance, info
    gaps = np.diff(times)
    if np.any(gaps <= 0) or gaps.max() > 3*np.median(gaps):
        info["reason"] = "observation_gap"
        return state, covariance, info
    positions = np.array([z for _, z in samples])
    centered = times - times.mean()
    denominator = centered @ centered
    velocity = centered @ (positions - positions.mean(axis=0)) / denominator
    fitted = positions.mean(axis=0) + centered[:, None]*velocity
    residual_variance = np.mean((positions - fitted)**2, axis=0)
    residual_scale = np.maximum(np.sqrt(residual_variance), 1e-9)
    segment_velocities = []
    for group in (slice(0, 5), slice(4, 9)):
        t = times[group] - times[group].mean()
        z = positions[group]
        segment_velocities.append(t @ (z-z.mean(axis=0)) / (t @ t))
    current_velocity = state[2]*np.array([np.cos(state[3]), np.sin(state[3])])
    # Below the existing stationary threshold, a heading has no reliable
    # direction. Do not treat its arbitrary sign as evidence of a reversal.
    if not reacquire and np.linalg.norm(current_velocity) < min_speed:
        info["reason"] = "unobservable_current_motion"
        return state, covariance, info
    # This is a stalled-motion recovery, not a general direction replacement.
    # A healthy-speed track can have small opposite lateral components while
    # its main movement is correct; replacing those magnifies box jitter.
    speed_ratio = REACQUISITION_SPEED_RATIO if reacquire else STALLED_SPEED_RATIO
    if np.linalg.norm(current_velocity) >= speed_ratio*np.linalg.norm(velocity):
        info["reason"] = "not_stalled"
        return state, covariance, info
    lag = fitted[-1] - state[:2]
    direction_or_underspeed = (np.abs(current_velocity) < speed_ratio*np.abs(velocity)
                              if reacquire else velocity*current_velocity < 0)
    axes = (direction_or_underspeed
            & (velocity*segment_velocities[0] > 0)
            & (velocity*segment_velocities[1] > 0)
            & (np.abs(velocity)*(times[-1]-times[0]) > MOTION_SIGNAL_RATIO*residual_scale)
            & (lag*velocity > 0)
            & (np.abs(lag) > MOTION_SIGNAL_RATIO*residual_scale))
    if reacquire:
        # R includes absolute localisation bias; use its scale as a floor,
        # while temporal fit residuals above retain the stricter 3x test.
        axes &= ((np.abs(lag) > REACQUISITION_NOISE_RATIO*np.sqrt(np.diag(measurement_r)))
                 & (np.abs(velocity)*(times[-1]-times[0])
                    > REACQUISITION_NOISE_RATIO*np.sqrt(np.diag(measurement_r))))
    info.update(reason="motion_consistent", recent_velocity=velocity.tolist(),
                estimated_velocity=current_velocity.tolist(), lag=lag.tolist(),
                fit_rmse=np.sqrt(residual_variance).tolist())
    if not axes.any() or np.linalg.norm(velocity) < min_speed:
        return state, covariance, info
    box_array = np.array([box for _, box in boxes])
    top = np.column_stack((box_array[:, 0]+box_array[:, 2]/2, box_array[:, 1]))
    bottom = top.copy()
    bottom[:, 1] += box_array[:, 3]
    top_velocity = centered @ (top-top.mean(axis=0)) / denominator
    bottom_velocity = centered @ (bottom-bottom.mean(axis=0)) / denominator
    top_speed, bottom_speed = np.linalg.norm(top_velocity), np.linalg.norm(bottom_velocity)
    if (bottom_speed <= 1e-12 or top_speed < BOX_TOP_SPEED_RATIO*bottom_speed
            or top_velocity @ bottom_velocity < BOX_DIRECTION_COSINE*top_speed*bottom_speed):
        info["reason"] = "box_shape_motion"
        return state, covariance, info

    # Transform the posterior covariance to Cartesian velocity coordinates.
    speed, heading = state[2:4]
    to_cartesian = np.zeros((5, 5))
    to_cartesian[0, 0] = to_cartesian[1, 1] = to_cartesian[4, 4] = 1
    to_cartesian[2, 2:4] = [np.cos(heading), -speed*np.sin(heading)]
    to_cartesian[3, 2:4] = [np.sin(heading), speed*np.cos(heading)]
    cart_covariance = to_cartesian @ covariance @ to_cartesian.T
    if reacquire:
        # At zero speed the polar->Cartesian Jacobian loses heading variance.
        # Reset both velocity uncertainties from measured slope uncertainty so
        # a reacquired heading never becomes spuriously certain.
        for component in (2, 3, 4):
            cart_covariance[component, :] = 0
            cart_covariance[:, component] = 0
        cart_covariance[2, 2], cart_covariance[3, 3] = (
            (np.diag(measurement_r)+residual_variance)/(times[-1]-times[0])**2)
        cart_covariance[4, 4] = covariance[4, 4]
    origin = state[:2].copy()
    for axis in np.flatnonzero(axes):
        origin[axis] = fitted[-1, axis]
        current_velocity[axis] = velocity[axis]
        # Discard cross-covariance for reset components and use conservative
        # observation-scale position and slope variances. Never zero P0/Q/R.
        for component in (axis, axis+2):
            cart_covariance[component, :] = 0
            cart_covariance[:, component] = 0
        variance = measurement_r[axis, axis] + residual_variance[axis]
        cart_covariance[axis, axis] = variance
        cart_covariance[axis+2, axis+2] = variance/(times[-1]-times[0])**2
    speed = float(np.linalg.norm(current_velocity))
    if speed <= np.finfo(float).eps:
        return state, covariance, {**info, "reason": "unobservable_heading"}
    heading = float(np.arctan2(current_velocity[1], current_velocity[0]))
    to_polar = np.zeros((5, 5))
    to_polar[0, 0] = to_polar[1, 1] = to_polar[4, 4] = 1
    to_polar[2, 2:4] = current_velocity/speed
    to_polar[3, 2:4] = [-current_velocity[1]/speed**2, current_velocity[0]/speed**2]
    state = np.array([*origin, speed, heading, 0.0])
    covariance = to_polar @ cart_covariance @ to_polar.T
    covariance = (covariance+covariance.T)/2
    info.update(reason="motion_reacquisition" if reacquire else "motion_recovery",
                recovery_axes=np.flatnonzero(axes).tolist(),
                forecast_origin=origin.tolist(), forecast_velocity=current_velocity.tolist())
    return state, covariance, info
