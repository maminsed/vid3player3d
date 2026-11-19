"""Selective racket-aware motion correction, independent of MotionLib serialization.

Coordinates are meters, seconds, Z-up; local quaternions are XYZW. No image
models, simulator, or training code is imported by this module.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_pose.utils.imitation_asset import BODY_NAMES, BODY_PARENTS
from uhc.utils.contact_ik import forward_kinematics


PROJECT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CorrectionSettings:
    head_displacement_m: float = .10
    forearm_correction_deg: float = 45.
    roll_step_deg: float = 5.
    target_angle_deg: float = 25.
    event_confidence: float = .6
    smoothing_s: float = .08
    roll_taper_s: float = .20
    groundstroke_cone_deg: float = 25.
    overhead_cone_deg: float = 60.
    preparation_s: float = .30
    recovery_s: float = .20
    support_hand_distance_m: float = .18
    support_hand_change_m: float = .01
    penetration_tolerance_m: float = .001
    correction_speed_deg_s: float = 600.
    correction_acceleration_deg_s2: float = 6000.

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if (self.event_confidence > 1 or self.target_angle_deg >= 90
                or max(self.groundstroke_cone_deg, self.overhead_cone_deg) >= 90
                or self.roll_step_deg > self.forearm_correction_deg):
            raise ValueError('Invalid confidence, angle, or roll step')


@dataclass
class MotionSequence:
    local_xyzw: np.ndarray
    root: np.ndarray
    offsets: np.ndarray
    parents: np.ndarray
    joint_names: tuple
    fps: float

    def validate(self):
        n, j = self.local_xyzw.shape[:2]
        if (self.local_xyzw.shape != (n, j, 4) or n < 5 or self.root.shape != (n, 3)
                or self.offsets.shape != (j, 3) or self.parents.shape != (j,)
                or len(self.joint_names) != j or len(set(self.joint_names)) != j):
            raise ValueError('Inconsistent sequence shapes or joint names')
        if self.parents[0] != -1 or any(p < 0 or p >= i for i, p in enumerate(self.parents[1:], 1)):
            raise ValueError('Expected a topologically ordered, single-root skeleton')
        if (not np.isfinite(self.fps) or self.fps <= 0
                or not all(np.isfinite(a).all() for a in (self.local_xyzw, self.root, self.offsets))
                or np.max(abs(np.linalg.norm(self.local_xyzw, axis=-1) - 1)) > 1e-4):
            raise ValueError('Invalid FPS, geometry, or quaternion norms')

    def geometry(self, quaternions=None):
        q = self.local_xyzw if quaternions is None else quaternions
        local = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(q.shape[:-1] + (3, 3))
        return forward_kinematics(local, self.offsets, self.parents, self.root)


@dataclass
class RacketProfile:
    hand: str
    joints: tuple
    head_offset: np.ndarray
    normal: np.ndarray
    shaft: np.ndarray
    radius: float
    half_thickness: float
    handle_length: float
    lower: np.ndarray
    upper: np.ndarray
    asset_path: str


def load_profile(hand, asset_path=None):
    """Read either anatomical attachment by name, including Nadal's body order."""
    if hand not in ('left', 'right'):
        raise ValueError('Profile requires left or right anatomical hand')
    prefix = 'L' if hand == 'left' else 'R'
    asset = Path(asset_path) if asset_path else PROJECT / 'vid2player/data/assets' / (
        'smpl_mesh_humanoid_nadal.xml' if hand == 'left' else 'smpl_mesh_humanoid_djokovic.xml')
    doc = ET.parse(asset).getroot()
    bodies = {b.get('name'): b for b in doc.findall('.//body')}
    wrist = bodies[prefix + '_Wrist']
    racket = wrist.find("body[@name='Racket']")
    if racket is None or racket.findall('joint'):
        raise ValueError('Expected a fixed racket attached to the selected anatomical wrist')
    for body in (wrist, racket):
        if (any(k in body.attrib for k in ('euler', 'axisangle', 'xyaxes', 'zaxis'))
                or not np.allclose(np.fromstring(body.get('quat', '1 0 0 0'), sep=' '), [1, 0, 0, 0])):
            raise ValueError('Racket profiles require identity body rest rotations')
    attachment = np.fromstring(racket.get('pos', '0 0 0'), sep=' ')
    face, handle = None, None
    for geom in racket.findall('geom'):
        if geom.get('type') != 'cylinder' or 'fromto' not in geom.attrib:
            raise ValueError('Profile requires cylinder racket geometry')
        ends = np.fromstring(geom.get('fromto'), sep=' ').reshape(2, 3)
        radius = float(geom.get('size').split()[0])
        if np.linalg.norm(ends[1] - ends[0]) <= 2 * radius:
            face = (ends, radius)
        else:
            handle = ends
    if face is None or handle is None:
        raise ValueError('Missing string-bed or handle geometry')
    center = attachment + face[0].mean(0)
    normal = face[0][1] - face[0][0]
    normal /= np.linalg.norm(normal)
    shaft = center / np.linalg.norm(center)
    if abs(normal @ shaft) > 1e-5:
        raise ValueError('Expected shaft tangent to the string bed')
    names = tuple(prefix + '_' + name for name in ('Shoulder', 'Elbow', 'Wrist'))
    limits = []
    compiler = doc.find('compiler')
    scale = 1. if compiler is not None and compiler.get('angle') == 'radian' else np.pi / 180
    for name in names:
        limits.append([np.fromstring(bodies[name].find(f"joint[@name='{name}_{axis}']").get('range'), sep=' ')
                       * scale for axis in ('x', 'y', 'z')])
    limits = np.asarray(limits)
    if limits.shape != (3, 3, 2) or not np.isfinite(limits).all():
        raise ValueError('Invalid arm limits')
    return RacketProfile(hand, names, center, normal, shaft, face[1],
                         float(np.linalg.norm(face[0][1]-face[0][0])/2),
                         min(.20, np.linalg.norm(handle[1] - handle[0])),
                         limits[..., 0], limits[..., 1], str(asset.resolve()))


def sequence_from_arrays(local_xyzw, global_xyzw, positions, fps):
    """Recover native rest offsets from cleaned MotionLib tensors; check all frames."""
    local_xyzw, global_xyzw, positions = [np.asarray(a, dtype=float) for a in
                                           (local_xyzw, global_xyzw, positions)]
    if local_xyzw.ndim != 3 or local_xyzw.shape[1:] != (24, 4):
        raise ValueError('MotionLib adapter requires 24-body MuJoCo order')
    if global_xyzw.shape != local_xyzw.shape or positions.shape != local_xyzw.shape[:2] + (3,):
        raise ValueError('Global/local MotionLib arrays disagree')
    parents = np.asarray(BODY_PARENTS)
    world = Rotation.from_quat(global_xyzw.reshape(-1, 4)).as_matrix().reshape(-1, 24, 3, 3)
    measured = np.einsum('tjik,tjk->tji', world[:, parents[1:]].transpose(0, 1, 3, 2),
                         positions[:, 1:] - positions[:, parents[1:]])
    offsets = np.zeros((24, 3))
    offsets[1:] = np.median(measured, axis=0)
    sequence = MotionSequence(local_xyzw, positions[:, 0].copy(), offsets, parents, tuple(BODY_NAMES), fps)
    sequence.validate()
    p, r = sequence.geometry()
    if np.max(abs(p - positions)) > 2e-5 or np.max(abs(r - world)) > 2e-5:
        raise ValueError('Saved transforms do not describe one consistent rigid skeleton')
    return sequence


def attack_envelope(sequence, profile, settings, net_direction):
    """Kinematic hypotheses only. A net-facing constraint is never paid for walking."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    pos, _ = sequence.geometry()
    ids = [sequence.joint_names.index(name) for name in profile.joints]
    shoulder, elbow, wrist = ids
    opposite = sequence.joint_names.index(('R' if profile.hand == 'left' else 'L') + '_Wrist')
    head = sequence.joint_names.index('Head')
    chest = sequence.joint_names.index('Chest')
    torso = float(np.median(np.linalg.norm(pos[:, chest] - pos[:, 0], axis=1)))
    if torso < .1:
        raise ValueError('Degenerate torso geometry')
    smooth = gaussian_filter1d(pos, max(.5, sequence.fps * .04), axis=0, mode='nearest')
    relative = (smooth[:, wrist] - smooth[:, 0]) / torso
    velocity = np.gradient(relative, 1 / sequence.fps, axis=0)
    forward = velocity @ net_direction
    arm_speed = np.linalg.norm(np.gradient((smooth[:, wrist] - smooth[:, shoulder]) / torso,
                                         1 / sequence.fps, axis=0), axis=1)
    overhead = (smooth[:, wrist, 2] - smooth[:, head, 2]) / torso
    peaks, _ = find_peaks(np.maximum(forward, 0), height=4., prominence=2.,
                          distance=max(1, round(.4 * sequence.fps)))
    weight = np.zeros(len(pos))
    cone = np.full(len(pos), settings.groundstroke_cone_deg)
    events = []
    times = np.arange(len(pos)) / sequence.fps
    for peak in peaks:
        lo, hi = max(0, peak-round(.2*sequence.fps)), min(len(pos), peak+round(.2*sequence.fps)+1)
        if arm_speed[peak] < 2 or arm_speed[lo:hi].max() > 35:
            continue
        is_overhead = bool(overhead[lo:hi].max() > .25)
        confidence = float(np.clip((forward[peak]-2) / 8, .2, 1.))
        distance = times - times[peak]
        extent = np.where(distance < 0, settings.preparation_s, settings.recovery_s)
        phase = np.clip(1 - abs(distance) / extent, 0, 1)
        envelope = confidence * phase * phase * (3 - 2 * phase)
        use = envelope > weight
        cone[use] = settings.overhead_cone_deg if is_overhead else settings.groundstroke_cone_deg
        weight = np.maximum(weight, envelope)
        events.append(dict(attack_frame=int(peak), kind='overhead_like' if is_overhead else 'groundstroke_like',
                           weight=confidence, timing='kinematic hypothesis; not measured contact'))
    support = np.linalg.norm(pos[:, wrist] - pos[:, opposite], axis=1) < settings.support_hand_distance_m
    return weight, np.radians(cone), support, events


def racket_clearance(sequence, profile, positions, wrist_world, wrist_id):
    """Cheap sampled racket clearance against ground, torso and head."""
    u, v = profile.shaft, np.cross(profile.normal, profile.shaft)
    theta = np.linspace(0, 2*np.pi, 12, endpoint=False)
    rim = profile.head_offset + profile.radius*(np.cos(theta)[:, None]*u + np.sin(theta)[:, None]*v)
    disk = np.concatenate((rim, profile.head_offset[None]))
    samples = np.concatenate((disk + profile.normal*profile.half_thickness,
                              disk - profile.normal*profile.half_thickness,
                              np.linspace(0, 1, 5)[:, None]*profile.head_offset))
    points = positions[:, wrist_id, None] + np.einsum('tij,kj->tki', wrist_world, samples)
    idx = sequence.joint_names.index
    a, b = positions[:, 0, None], positions[:, idx('Chest'), None]
    direction = b-a
    t = np.sum((points-a)*direction, axis=-1)/np.maximum(np.sum(direction*direction, axis=-1), 1e-12)
    nearest = a + np.clip(t, 0, 1)[..., None]*direction
    radius = np.median(np.linalg.norm(positions[:, idx('L_Shoulder')]-positions[:, idx('R_Shoulder')], axis=-1))*.32
    return np.stack((points[..., 2]-.015,
                     np.linalg.norm(points-nearest, axis=-1)-radius-.015,
                     np.linalg.norm(points-positions[:, idx('Head'), None], axis=-1)-.125), axis=-1)


def correction_metrics(sequence, profile, original, corrected, weight, cone):
    ids = [sequence.joint_names.index(name) for name in profile.joints]
    p0, r0 = sequence.geometry(original)
    p1, r1 = sequence.geometry(corrected)
    w = ids[-1]
    h0 = p0[:, w] + np.einsum('tij,j->ti', r0[:, w], profile.head_offset)
    h1 = p1[:, w] + np.einsum('tij,j->ti', r1[:, w], profile.head_offset)
    aa0 = Rotation.from_quat(original[:, ids].reshape(-1, 4)).as_rotvec().reshape(-1, 3, 3)
    aa1 = Rotation.from_quat(corrected[:, ids].reshape(-1, 4)).as_rotvec().reshape(-1, 3, 3)
    delta = (Rotation.from_quat(corrected[:, ids].reshape(-1, 4)) *
             Rotation.from_quat(original[:, ids].reshape(-1, 4)).inv()).as_rotvec().reshape(-1, 3, 3)
    result = dict(time_s=np.arange(len(original))/sequence.fps, orientation_weight=weight,
                  cone_deg=np.degrees(cone), correction_rotvec=delta,
                  correction_deg=np.degrees(np.linalg.norm(delta, axis=-1)),
                  wrist_displacement_m=np.linalg.norm(p1[:, w]-p0[:, w], axis=-1),
                  head_displacement_m=np.linalg.norm(h1-h0, axis=-1))
    for label, aa, world in [('before', aa0, r0), ('after', aa1, r1)]:
        normal = np.einsum('tij,j->ti', world[:, w], profile.normal)
        # The face plane's error is sign-independent; +Y/-Y are equivalent here.
        result['face_angle_'+label+'_deg'] = np.degrees(np.arccos(np.clip(abs(normal[:, 1]), 0, 1)))
        violation = np.maximum(np.maximum(profile.lower-aa, aa-profile.upper), 0)
        result['joint_violation_'+label+'_deg'] = np.degrees(violation.max(axis=(1, 2)))
    return result


def correct_sequence(sequence, profile, settings=None, device='cpu', progress=None):
    """Repair wrists, then accept small, coherent net-facing roll augmentations.

    NumPy/SciPy only; device is retained for CLI compatibility and rendering.
    Alignment rejection never reverts the independent wrist repair.
    """
    from scipy.ndimage import gaussian_filter1d
    from time import perf_counter
    started = perf_counter()
    s = settings or CorrectionSettings()
    sequence.validate()
    pos, world = sequence.geometry()
    if np.any(abs(pos[:, 0, 1]) < .5) or np.min(pos[:, 0, 1])*np.max(pos[:, 0, 1]) < 0:
        raise ValueError('Player side is ambiguous or crosses the net')
    net = np.array([0., 1. if np.median(pos[:, 0, 1]) < 0 else -1., 0.])
    weight, cone, support, events = attack_envelope(sequence, profile, s, net)
    ids = [sequence.joint_names.index(name) for name in profile.joints]
    sh, el, wr = ids
    n = len(pos)
    output = sequence.local_xyzw.copy()
    source_wrist = Rotation.from_quat(output[:, wr]).as_rotvec()
    clipped = np.clip(source_wrist, profile.lower[2], profile.upper[2])
    correction = gaussian_filter1d(clipped-source_wrist, max(.5, s.smoothing_s*sequence.fps), axis=0, mode='nearest')
    repaired = np.clip(source_wrist+correction, profile.lower[2], profile.upper[2])
    # Keep valid, unaffected samples byte-identical.
    changed = np.linalg.norm(repaired-source_wrist, axis=-1) > 1e-9
    if changed.any():
        output[changed, wr] = Rotation.from_rotvec(repaired[changed]).as_quat()
    wrist_local = Rotation.from_quat(output[:, wr]).as_matrix()
    elbow_local = Rotation.from_quat(output[:, el]).as_matrix()
    baseline_world = world[:, el] @ wrist_local
    source_head = pos[:, wr] + np.einsum('tij,j->ti', world[:, wr], profile.head_offset)
    clearance = racket_clearance(sequence, profile, pos, baseline_world, wr)
    threshold = np.minimum(clearance, 0)-s.penetration_tolerance_m
    source_anchor = pos[:, wr] + np.einsum('tij,j->ti', world[:, wr], profile.shaft*.10)
    axis = sequence.offsets[wr]/np.linalg.norm(sequence.offsets[wr])
    rolls = np.zeros(n)
    records = []
    occupied = np.zeros(n, dtype=bool)
    angles = np.arange(s.roll_step_deg, s.forearm_correction_deg+1e-8, s.roll_step_deg)
    angles = np.ravel(np.column_stack((angles, -angles)))
    candidates = [dict(event, candidate_frame=event['attack_frame']+offset)
                  for event in events for offset in (0, -1, 1, -2, 2, -3, 3)]
    accepted_events = set()
    for event in candidates:
        if event['attack_frame'] in accepted_events:
            continue
        peak = event['candidate_frame']
        if peak < 0 or peak >= n:
            continue
        if event['kind'] != 'groundstroke_like' or event['weight'] < s.event_confidence:
            continue
        times = (np.arange(n)-peak)/sequence.fps
        # Flat center and cosine transitions; one roll direction per event.
        duration = np.where(times < 0, s.preparation_s, s.recovery_s)
        phase = np.clip((duration-abs(times))/s.roll_taper_s, 0, 1)
        envelope = .5-.5*np.cos(np.pi*phase)
        frames = np.flatnonzero(envelope > 0)
        core = np.zeros(n, dtype=bool)
        core[peak] = True
        record = dict(attack_frame=int(event['attack_frame']), target_frame=int(peak), start=int(frames[0]), end=int(frames[-1]+1), accepted=False,
                      reason='No small safe roll reaches target')
        if occupied[frames].any() or not core.any():
            record['reason'] = 'Overlapping or insufficient event context'
            records.append(record)
            continue
        base_normal = np.einsum('tij,j->ti', baseline_world, profile.normal)
        sign = 1 if base_normal[peak] @ net >= 0 else -1
        base_error = np.degrees(np.arccos(np.clip(sign*(base_normal @ net), -1, 1)))
        if base_error[core].mean() <= s.target_angle_deg:
            accepted_events.add(event['attack_frame'])
            record['reason'] = 'Already aligned'
            records.append(record)
            continue
        for angle in angles:
            roll = np.radians(angle)*envelope
            speed = np.gradient(roll)*sequence.fps
            acceleration = np.gradient(speed)*sequence.fps
            if (np.degrees(abs(speed)).max() > s.correction_speed_deg_s
                    or np.degrees(abs(acceleration)).max() > s.correction_acceleration_deg_s2):
                continue
            rotation = Rotation.from_rotvec(roll[:, None]*axis).as_matrix()
            local = elbow_local @ rotation
            aa = Rotation.from_matrix(local[frames]).as_rotvec()
            if np.any(aa < profile.lower[1]-1e-8) or np.any(aa > profile.upper[1]+1e-8):
                continue
            candidate_world = world[:, el] @ rotation @ wrist_local
            normal = np.einsum('tij,j->ti', candidate_world, profile.normal)
            error = np.degrees(np.arccos(np.clip(sign*(normal @ net), -1, 1)))
            if not np.all(error[core] <= s.target_angle_deg):
                continue
            head = pos[:, wr] + np.einsum('tij,j->ti', candidate_world, profile.head_offset)
            if np.any(np.linalg.norm(head[frames]-source_head[frames], axis=-1) > s.head_displacement_m):
                continue
            anchor = pos[:, wr] + np.einsum('tij,j->ti', candidate_world, profile.shaft*.10)
            if np.any(support[frames] & (np.linalg.norm(anchor[frames]-source_anchor[frames], axis=-1) > s.support_hand_change_m)):
                continue
            gaps = racket_clearance(sequence, profile, pos, candidate_world, wr)
            if np.any(gaps[frames] < threshold[frames]):
                continue
            rolls += roll
            occupied[frames] = True
            accepted_events.add(event['attack_frame'])
            record.update(accepted=True, reason='Small safe roll', roll_deg=float(angle))
            break
        records.append(record)
        if progress:
            progress(record)
    changed_roll = abs(rolls) > 1e-10
    if changed_roll.any():
        rotation = Rotation.from_rotvec(rolls[changed_roll, None]*axis).as_matrix()
        output[changed_roll, el] = Rotation.from_matrix(elbow_local[changed_roll] @ rotation).as_quat()
    # Match input signs; stored velocities use relative rotations, not components.
    output *= np.where(np.sum(output*sequence.local_xyzw, axis=-1) < 0, -1., 1.)[..., None]
    metrics = correction_metrics(sequence, profile, sequence.local_xyzw, output, weight, cone)
    metrics.update(support_hand_active=support, forearm_roll_deg=np.degrees(rolls),
                   alignment_selected=occupied)
    for label, aa in [('before', source_wrist), ('after', repaired)]:
        violation = np.maximum(np.maximum(profile.lower[2]-aa, aa-profile.upper[2]), 0)
        metrics['wrist_violation_'+label+'_deg'] = np.degrees(violation.max(-1))
    ground = (weight > .1) & (np.degrees(cone) < s.overhead_cone_deg-1e-6)
    report = dict(settings=asdict(s), hand=profile.hand, asset=profile.asset_path,
                  events=events, alignment_intervals=records,
                  changed_frames=int(np.any(output != sequence.local_xyzw, axis=(1, 2)).sum()),
                  correction_elapsed_s=perf_counter()-started,
                  orientation_source='Kinematic hypotheses; no measured contact',
                  limitations=['Shot confidence is heuristic', 'Sampled collision proxies',
                               'Wrist repair may change the racket path beyond alignment budgets'])
    for label in ('before', 'after'):
        report['joint_limit_frames_'+label] = int((metrics['joint_violation_'+label+'_deg'] > .001).sum())
        report['wrist_limit_frames_'+label] = int((metrics['wrist_violation_'+label+'_deg'] > .001).sum())
        report['groundstroke_frames_within_target_'+label] = int((ground & (metrics['face_angle_'+label+'_deg'] <= s.target_angle_deg)).sum())
        report['active_face_angle_'+label+'_deg'] = float(metrics['face_angle_'+label+'_deg'][ground].mean()) if ground.any() else None
    report['alignment_changed_frames'] = int(changed_roll.sum())
    report['groundstroke_frames'] = int(ground.sum())
    report['groundstroke_frames_without_alignment'] = int((ground & ~changed_roll).sum())
    return output, metrics, report
