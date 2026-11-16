"""Infer vertical support separately from stationary foot locks. Meters, Z up.

Low GVHMR stationarity is not evidence of flight. Geometry supplies additional
support observations; bilateral sole excursions and pelvis dynamics protect
candidate flight intervals. These remain monocular estimates, not contact truth.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


@dataclass(frozen=True)
class GroundSettings:
    enter_probability: float = .8
    exit_probability: float = .5
    min_contact_frames: int = 3
    max_horizontal_speed_mps: float = .75
    max_relative_foot_height_m: float = .08
    clearance_m: float = .002
    huber_m: float = .02
    smoothing_seconds: float = .10
    robust_iterations: int = 5
    geometry_min_contact_frames: int = 2
    max_support_clearance_m: float = .012
    flight_smoothing_seconds: float = .045
    flight_transition_seconds: float = .10
    min_flight_seconds: float = .10
    max_flight_seconds: float = 1.30
    min_flight_clearance_m: float = .025
    min_flight_downward_acceleration_mps2: float = 2.5


def _runs(mask):
    edges = np.r_[0, np.flatnonzero(np.diff(mask)) + 1, len(mask)]
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if mask[a]]


def _remove_short_runs(mask, minimum):
    result = mask.copy()
    for a, b in _runs(result):
        if b-a < minimum:
            result[a:b] = False
    return result


def _smooth_motion(values, sigma):
    """Smooth with linear extrapolation so clip edges do not invent acceleration."""
    padding = int(np.ceil(4*sigma))+2
    width = min(len(values), max(2, int(np.ceil(sigma))))
    start_slope = np.median(np.diff(values[:width]))
    end_slope = np.median(np.diff(values[-width:]))
    extended = np.r_[values[0]+np.arange(-padding, 0)*start_slope, values,
                     values[-1]+np.arange(1, padding+1)*end_slope]
    return gaussian_filter1d(extended, sigma)[padding:-padding]


def foot_vertex_indices(skinning_weights):
    """Anatomical foot regions in SMPL's joint order, including ankle/toe skin."""
    weights = np.asarray(skinning_weights)
    if weights.ndim != 2 or weights.shape[1] < 12 or not np.isfinite(weights).all():
        raise ValueError('Expected finite SMPL vertex/joint skinning weights')
    regions = tuple(np.flatnonzero(weights[:, joints].sum(axis=1) > .5)
                    for joints in ((7, 10), (8, 11)))
    if any(not len(region) for region in regions):
        raise ValueError('SMPL skinning weights contain no foot vertices')
    return regions


def get_foot_vertices(verts, foot_indices):
    """Select validated left/right regions; never guess SMPL vertex numbers."""
    if len(foot_indices) != 2 or any(not len(region) for region in foot_indices):
        raise ValueError('Expected nonempty left/right foot vertex regions')
    return tuple(verts[:, region, :] for region in foot_indices)


def detect_support(foot_heights, probabilities, foot_joints, fps, settings=None):
    """Strict stationary support for horizontal foot locks, before grounding.

    No absolute ground-height gate: the input may float by an arbitrary amount.
    Ankle/toe channels are L ankle, L toe, R ankle, R toe. They are evidence of
    stationarity, not force measurements or heel/toe surface labels.
    """
    settings = settings or GroundSettings()
    n = len(foot_heights)
    speed = np.linalg.norm(np.gradient(foot_joints[..., :2], axis=0), axis=-1) * fps
    stationary = np.zeros((n, 4), dtype=bool)
    active = np.zeros(4, dtype=bool)
    for t in range(n):
        active = (probabilities[t] >= np.where(active, settings.exit_probability,
                                               settings.enter_probability))
        active &= speed[t] <= settings.max_horizontal_speed_mps
        stationary[t] = active
    support = stationary.reshape(n, 2, 2).any(axis=2)
    support &= (foot_heights - foot_heights.min(axis=1, keepdims=True)
                <= settings.max_relative_foot_height_m)
    for side in range(2):
        edges = np.r_[0, np.flatnonzero(np.diff(support[:, side])) + 1, n]
        for start, end in zip(edges[:-1], edges[1:]):
            if end - start < settings.min_contact_frames:
                support[start:end, side] = False
    return support, speed


def infer_support_states(heights, probabilities, joints, fps, settings, pelvis_height):
    """Recover rolling/brief supports and protect temporally consistent flight.

    A slow ankle OR toe near the lower sole is positive geometric evidence even
    when GVHMR predicts movement. Flight requires a bilateral sole excursion,
    a matching pelvis excursion, and sustained downward pelvis acceleration.
    Absolute input height is never used. Short acceleration-supported intervals
    are used unless high-confidence contacts bracket the entire excursion.
    """
    n = len(heights)
    stationary, speed = detect_support(heights, probabilities, joints, fps, settings)
    near_lower = heights-heights.min(axis=1, keepdims=True) <= settings.max_relative_foot_height_m
    slow = speed.reshape(n, 2, 2).min(axis=2) <= settings.max_horizontal_speed_mps
    geometry = slow & near_lower
    for side in range(2):
        geometry[:, side] = _remove_short_runs(geometry[:, side], settings.geometry_min_contact_frames)

    sigma = max(.5, settings.flight_smoothing_seconds*fps)
    sole = _smooth_motion(heights.min(axis=1), sigma)
    pelvis = _smooth_motion(pelvis_height, sigma)
    acceleration = np.gradient(np.gradient(pelvis))*fps**2
    peaks, _ = find_peaks(sole, prominence=settings.min_flight_clearance_m,
                          distance=max(1, int(.12*fps)))
    minima = np.r_[0, find_peaks(-sole)[0], n-1]
    flight = np.zeros(n, dtype=bool)
    intervals = []
    strict_frames = np.flatnonzero(stationary.any(axis=1))
    for peak in peaks:
        a, b = int(minima[minima < peak][-1]), int(minima[minima > peak][0])
        # Strong stationary contacts can bound long, gentle jumps. Otherwise
        # don't label a long reconstruction-height hump as one extended flight.
        before, after = strict_frames[strict_frames < peak], strict_frames[strict_frames > peak]
        bracketed = bool(len(before) and len(after)
                         and (after[0]-before[-1])/fps <= settings.max_flight_seconds)
        if bracketed:
            a, b = int(before[-1]), int(after[0])
        if not bracketed:
            negative = acceleration < -settings.min_flight_downward_acceleration_mps2
            nearby = [r for r in _runs(negative) if r[0]-2 <= peak < r[1]+2]
            if not nearby:
                continue
            left, right = min(nearby, key=lambda r: abs((r[0]+r[1])/2-peak))
            # Smoothing spreads the positive takeoff/landing impulses into
            # adjacent flight samples. Include their transition width rather
            # than using the negative-acceleration core as the entire flight.
            padding = max(2, int(np.ceil(settings.flight_transition_seconds*fps)))
            a, b = max(a, left-padding), min(b, right+padding-1)
        if not (a < peak < b and settings.min_flight_seconds <= (b-a)/fps <= settings.max_flight_seconds):
            continue
        frames = np.arange(a, b+1)
        sole_lift = sole[a:b+1]-np.interp(frames, [a, b], sole[[a, b]])
        pelvis_lift = pelvis[a:b+1]-np.interp(frames, [a, b], pelvis[[a, b]])
        k = int(peak-a)
        if (sole_lift[k] < settings.min_flight_clearance_m
                or pelvis_lift.max() < settings.min_flight_clearance_m
                or abs(int(pelvis_lift.argmax())-k)/fps > .15):
            continue
        core = (sole_lift > .4*sole_lift[k]) & (pelvis_lift > .4*pelvis_lift.max())
        if (core.sum() < 2
                or np.mean(acceleration[a:b+1][core] < -settings.min_flight_downward_acceleration_mps2) < .5
                or np.median(acceleration[a:b+1][core]) < -20.):
            continue
        # Both feet must clear the SAME floor baseline. A foot already in swing
        # at takeoff may descend during a genuine jump; requiring each foot to
        # rise above its own endpoint trajectory would erase those jumps.
        fraction = k/(b-a)
        common_floor = (1-fraction)*sole[a]+fraction*sole[b]
        if heights[peak].min()-common_floor < .015 or stationary[a+1:b].any(axis=1).mean() > .2:
            continue
        flight[a+1:b] = True
        intervals.append((a+1, b, int(peak)))  # End exclusive.

    # Truncated airborne ends need not contain a complete arc. Preserve a short
    # raised, low-confidence boundary relative to a reliable adjacent contact;
    # require a matching pelvis displacement, not just a raised swing foot.
    if len(strict_frames):
        first, last = strict_frames[[0, -1]]
        if (0 < first <= settings.max_flight_seconds*fps
                and sole[0]-sole[first] > settings.min_flight_clearance_m
                and pelvis[0]-pelvis[first] > settings.min_flight_clearance_m
                and np.count_nonzero(acceleration[:first] < -settings.min_flight_downward_acceleration_mps2) >= 2):
            flight[:first] = True
        if (0 < n-1-last <= settings.max_flight_seconds*fps
                and sole[-1]-sole[last] > settings.min_flight_clearance_m
                and pelvis[-1]-pelvis[last] > settings.min_flight_clearance_m
                and np.count_nonzero(acceleration[last+1:] < -settings.min_flight_downward_acceleration_mps2) >= 2):
            flight[last+1:] = True

    # Strong planted evidence wins at transition frames. In particular, a
    # smoothed airborne boundary must not consume the first landing contact.
    flight[stationary.any(axis=1)] = False
    support = (geometry | stationary) & ~flight[:, None]
    confidence = np.maximum(probabilities.reshape(n, 2, 2).max(axis=2),
                            .25*np.exp(-.5*(speed.reshape(n, 2, 2).min(axis=2)
                                           / settings.max_horizontal_speed_mps)**2))
    return support, speed, {
        'stationary_support_mask': stationary & ~flight[:, None],
        'geometry_support_mask': geometry & ~flight[:, None],
        'support_confidence': np.where(support, confidence, 0.),
        'flight_mask': flight,
        'flight_candidates': np.asarray(intervals, dtype=int).reshape(-1, 3),
        'flight_intervals': np.asarray(_runs(flight), dtype=int).reshape(-1, 2),
        'pelvis_acceleration_mps2': acceleration,
    }


def fit_vertical_drift(foot_heights, probabilities, foot_joints, mesh_minimum,
                       fps=30., settings=None, *, pelvis_height=None):
    """Fit a robust piecewise-linear bias with an explicit mesh floor guard.

    Knots occur at inferred vertical supports, including nonstationary contacts.
    Weighted Huber residuals fit the lowest sole; second differences penalize
    changes of slope
    (a steadily growing bias is allowed). Support frames obey b[t] <=
    mesh_minimum[t] - clearance. Elsewhere, any needed upward safety lift is
    separate, so a low pose inside a long gap cannot warp the contact fit. This
    guard never pulls an airborne sole down. Unsupported ends hold the nearest
    knot; no-contact clips fail explicitly rather than inventing contacts.
    """
    settings = settings or GroundSettings()
    heights = np.asarray(foot_heights, dtype=float)
    probability = np.asarray(probabilities, dtype=float)
    joints = np.asarray(foot_joints, dtype=float)
    minimum = np.asarray(mesh_minimum, dtype=float)
    n = len(heights)
    if (n < 2 or heights.shape != (n, 2) or probability.shape != (n, 4)
            or joints.shape != (n, 4, 3) or minimum.shape != (n,)):
        raise ValueError('Invalid grounding input shapes')
    if (not all(np.isfinite(x).all() for x in (heights, probability, joints, minimum))
            or not np.isfinite(fps) or fps <= 0 or np.any((probability < 0) | (probability > 1))):
        raise ValueError('Grounding inputs must be finite, with positive FPS and probabilities in [0, 1]')
    if (settings.huber_m <= 0 or settings.smoothing_seconds < 0
            or settings.clearance_m < 0 or settings.robust_iterations < 1
            or settings.min_contact_frames < 1):
        raise ValueError('Invalid ground correction settings')
    if (settings.geometry_min_contact_frames < 1 or settings.max_support_clearance_m < 0
            or settings.max_horizontal_speed_mps <= 0 or settings.flight_smoothing_seconds < 0
            or settings.flight_transition_seconds < 0
            or not 0 < settings.min_flight_seconds <= settings.max_flight_seconds
            or settings.min_flight_clearance_m <= 0
            or settings.min_flight_downward_acceleration_mps2 <= 0):
        raise ValueError('Invalid support/flight settings')
    has_pelvis = pelvis_height is not None
    pelvis = np.asarray(pelvis_height if has_pelvis else heights.min(axis=1), dtype=float)
    if pelvis.shape != (n,) or not np.isfinite(pelvis).all():
        raise ValueError('Expected finite pelvis height with shape (frames,)')
    support, speed, states = infer_support_states(heights, probability, joints, fps, settings, pelvis)
    knots = np.flatnonzero(support.any(axis=1))
    if not len(knots):
        raise ValueError('No credible foot-support intervals; vertical drift is unobservable. '
                         'Inspect the source video/stationary predictions; no all-frame fallback is used.')
    # Linear interpolation also explicitly enforces straight drift across flight.
    interpolation = np.zeros((n, len(knots)))
    frames = np.arange(n)
    right = np.clip(np.searchsorted(knots, frames), 0, len(knots)-1)
    left = np.maximum(right-1, 0)
    fraction = np.divide(frames-knots[left], knots[right]-knots[left],
                         out=np.zeros(n), where=knots[right] != knots[left])
    fraction = np.clip(fraction, 0., 1.)
    interpolation[frames, left] += 1-fraction
    interpolation[frames, right] += fraction
    design = interpolation[knots]
    observed = heights[knots].min(axis=1)-settings.clearance_m
    base_weights = states['support_confidence'][knots].max(axis=1)
    # Second differences are expressed as acceleration, making smoothing stable
    # with respect to FPS. Exclude held endpoints from the curvature penalty.
    inside = interpolation[knots[0]:knots[-1]+1]
    curvature = np.diff(inside, n=2, axis=0) * fps**2
    regularizer = settings.smoothing_seconds**2 * curvature
    ceiling = minimum - settings.clearance_m
    support_ceiling = ceiling[knots]
    # The floor inequality alone cannot prevent hovering. At inferred supports,
    # also cap sole clearance; report conflicts with a lower non-foot body part.
    support_floor = np.minimum(observed-settings.max_support_clearance_m, support_ceiling)
    floor_conflict = support_ceiling < observed-settings.max_support_clearance_m-1e-7
    bias = np.clip(observed, support_floor, support_ceiling)
    for _ in range(settings.robust_iterations):
        residual = design @ bias - observed
        weights = base_weights * np.minimum(1., settings.huber_m / np.maximum(np.abs(residual), 1e-12))
        # Evaluate squared residuals directly. Expanding x'Hx-2x'g loses
        # precision when an affine bias already has essentially zero loss.
        last_result = minimize(
            lambda x: .5*np.sum(weights*(design @ x-observed)**2)
                      + .5*np.sum((regularizer @ x)**2),
            bias, jac=lambda x: design.T @ (weights*(design @ x-observed))
                               + regularizer.T @ (regularizer @ x), method='L-BFGS-B',
            bounds=list(zip(support_floor, support_ceiling)),
            options={'maxiter': 3000, 'ftol': 1e-14, 'gtol': 1e-7, 'maxcor': 20, 'maxls': 50})
        if not last_result.success:
            raise RuntimeError(f'Ground drift optimization failed: {last_result.message}')
        change = np.max(np.abs(last_result.x-bias))
        bias = last_result.x
        if change < 1e-6:
            break
    baseline_drift = interpolation @ bias
    if np.max(baseline_drift[knots]-support_ceiling) > 1e-6:
        raise RuntimeError('Ground drift fit violated the mesh floor constraint')
    # Rounding only at constrained knots; never use a low unsupported pose as a
    # contact observation. Safety lifts may alter flight shape where the input
    # and supported baseline are incompatible; expose these frames explicitly.
    baseline_drift -= max(0., float(np.max(baseline_drift[knots]-support_ceiling)))
    safety_lift = np.maximum(baseline_drift-ceiling, 0.)
    drift = baseline_drift-safety_lift
    supported = support.any(axis=1)
    gap_edges = np.r_[0, np.flatnonzero(np.diff(~supported))+1, n]
    gaps = [end-start for start, end in zip(gap_edges[:-1], gap_edges[1:]) if not supported[start]]
    sole_after = heights[supported].min(axis=1)-drift[supported]
    residual = sole_after-settings.clearance_m
    summary = {
        'method': 'geometry_support_and_flight_piecewise_linear_drift_v2',
        'settings': asdict(settings), 'support_frames_left_right': support.sum(axis=0).tolist(),
        'support_frame_count': int(supported.sum()),
        'stationary_support_frame_count': int(states['stationary_support_mask'].any(axis=1).sum()),
        'geometry_recovered_support_frames': int((supported & ~states['stationary_support_mask'].any(axis=1)).sum()),
        'flight_frame_count': int(states['flight_mask'].sum()),
        'flight_pelvis_source': 'SMPL pelvis' if has_pelvis else 'lowest sole proxy (no independent pelvis supplied)',
        'unsupported_prefix_frames': int(knots[0]), 'unsupported_suffix_frames': int(n-1-knots[-1]),
        'longest_unsupported_seconds': float(max(gaps, default=0)/fps),
        'drift_start_end_m': [float(drift[0]), float(drift[-1])],
        'contact_height_abs_p95_m': float(np.percentile(np.abs(sole_after), 95)),
        'contact_clearance_error_abs_p95_m': float(np.percentile(np.abs(residual), 95)),
        'support_floor_conflict_frames': int(floor_conflict.sum()),
        'minimum_pre_ik_mesh_height_m': float((minimum-drift).min()),
        'floor_constraint_frames': int(np.count_nonzero(np.abs(drift-ceiling) < 1e-5)),
        'safety_lift_frames': int(np.count_nonzero(safety_lift > 1e-6)),
        'maximum_safety_lift_m': float(safety_lift.max()),
        'contact_source': 'geometry-supported vertical contact with bilateral/pelvis flight checks; strict stationarity only for foot locks; predicted',
        'unsupported_policy': 'baseline linear between supports, held outside; separate upward floor guard; no contacts is an error',
    }
    review_reasons = []
    if summary['longest_unsupported_seconds'] > 1.:
        review_reasons.append('more than one second without credible support observations')
    if summary['contact_height_abs_p95_m'] > .05:
        review_reasons.append('95th percentile support sole height exceeds 5 cm after drift correction')
    if summary['support_frame_count'] < max(6, .05*n):
        review_reasons.append('sparse support evidence (fewer than 6 frames or 5 percent of clip)')
    if summary['maximum_safety_lift_m'] > .02:
        review_reasons.append('unsupported poses require more than 2 cm of upward safety lift')
    if floor_conflict.any():
        review_reasons.append('a lower body surface prevents grounding the lowest sole at some inferred supports')
    if summary['geometry_recovered_support_frames']:
        review_reasons.append('vertical supports recovered from geometry; validate contact/flight against source video')
    if not has_pelvis:
        review_reasons.append('flight inference lacks an independent pelvis trajectory')
    summary['requires_review'] = bool(review_reasons)
    summary['review_reasons'] = review_reasons
    return drift, {**states, 'summary': summary, 'drift_m': drift,
                   'baseline_drift_m': baseline_drift, 'safety_lift_m': safety_lift,
                   'support_mask': support,
                   'foot_height_before_m': heights, 'foot_height_after_m': heights-drift[:, None],
                   'horizontal_joint_speed_mps': speed, 'knot_frames': knots,
                   'floor_constraint_active': np.abs(drift-ceiling) < 1e-5}
