"""Conservative racket-aware arm IK, independent of MotionLib serialization.

Coordinates are meters, seconds, Z-up; local quaternions are XYZW. No image
models, simulator, or training code is imported by this module.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from embodied_pose.utils.imitation_asset import BODY_NAMES, BODY_PARENTS
from uhc.utils.contact_ik import forward_kinematics


PROJECT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CorrectionSettings:
    wrist_displacement_m: float = .02
    contact_head_displacement_m: float = .03
    head_displacement_m: float = .05
    shoulder_correction_deg: float = 15.
    forearm_correction_deg: float = 90.
    wrist_correction_deg: float = 45.
    elbow_opening_change_deg: float = 10.
    correction_speed_deg_s: float = 600.
    correction_acceleration_deg_s2: float = 6000.
    groundstroke_cone_deg: float = 45.
    overhead_cone_deg: float = 60.
    preparation_s: float = .30
    recovery_s: float = .20
    support_hand_distance_m: float = .18
    support_hand_change_m: float = .01
    penetration_tolerance_m: float = .001
    window_frames: int = 18
    overlap_frames: int = 6
    knot_spacing_frames: int = 3
    max_iterations: int = 100
    constraint_tolerance: float = 2e-5

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('window_frames', 'overlap_frames', 'knot_spacing_frames', 'max_iterations'):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int):
                raise ValueError(f'{name} must be an integer')
        if self.window_frames < 5 or self.overlap_frames >= self.window_frames:
            raise ValueError('Require window_frames >= 5 and overlap_frames < window_frames')
        if max(self.groundstroke_cone_deg, self.overhead_cone_deg) >= 90:
            raise ValueError('Orientation cones must be smaller than 90 degrees')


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


def _torch_functions(torch):
    def mul(a, b):
        av, bv = a[..., :3], b[..., :3]
        return torch.cat((a[..., 3:] * bv + b[..., 3:] * av + torch.cross(av, bv, dim=-1),
                          a[..., 3:] * b[..., 3:] - (av * bv).sum(-1, keepdim=True)), -1)

    def inverse(q):
        return torch.cat((-q[..., :3], q[..., 3:]), -1)

    def rotate(q, v):
        v = torch.broadcast_to(v, q.shape[:-1] + (3,))
        uv = torch.cross(q[..., :3], v, dim=-1)
        return v + 2 * (q[..., 3:] * uv + torch.cross(q[..., :3], uv, dim=-1))

    def exp(x):
        angle = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return torch.cat((.5 * torch.sinc(angle / (2 * np.pi)) * x, torch.cos(angle / 2)), -1)

    def log(q):
        q = torch.where(q[..., 3:] < 0, -q, q)
        sine = torch.linalg.vector_norm(q[..., :3], dim=-1, keepdim=True)
        scale = 2 * torch.atan2(sine, q[..., 3:]) / sine.clamp_min(1e-12)
        return q[..., :3] * torch.where(sine < 1e-7, 2 + sine.square() / 3, scale)
    return mul, inverse, rotate, exp, log


class ArmProblem:
    """One source sequence; evaluate small window solves with explicit Jacobians."""
    def __init__(self, sequence, profile, settings, weight, cone, support, net_direction, device):
        import torch
        self.torch, self.device = torch, device
        self.sequence, self.profile, self.settings = sequence, profile, settings
        self.ids = [sequence.joint_names.index(name) for name in profile.joints]
        sh, el, wr = self.ids
        if sequence.parents[el] != sh or sequence.parents[wr] != el:
            raise ValueError('Expected a direct shoulder/elbow/wrist chain')
        self.mul, self.inv, self.rotate, self.exp, self.log = _torch_functions(torch)
        self.tensor = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=device)
        pos, world = sequence.geometry()
        global_q = Rotation.from_matrix(world.reshape(-1, 3, 3)).as_quat().reshape(-1, len(sequence.parents), 4)
        self.source_pos = pos
        self.local = self.tensor(sequence.local_xyzw[:, self.ids])
        self.parent = self.tensor(global_q[:, sequence.parents[sh]])
        self.shoulder = self.tensor(pos[:, sh])
        self.offsets = self.tensor(sequence.offsets[self.ids[1:]])
        self.head_offset, self.normal, self.shaft = [self.tensor(v) for v in
                                                    (profile.head_offset, profile.normal, profile.shaft)]
        self.net = self.tensor(net_direction)
        self.weight, self.cone, self.support = [self.tensor(v) for v in (weight, cone, support)]
        self.lower, self.upper = self.tensor(profile.lower), self.tensor(profile.upper)
        self.caps = self.tensor(np.radians([settings.shoulder_correction_deg,
                                           settings.forearm_correction_deg, settings.wrist_correction_deg]))
        other = sequence.joint_names.index(('R' if profile.hand == 'left' else 'L') + '_Wrist')
        self.other = self.tensor(pos[:, other])
        self.torso_a = self.tensor(pos[:, sequence.joint_names.index('Pelvis')])
        self.torso_b = self.tensor(pos[:, sequence.joint_names.index('Chest')])
        left = sequence.joint_names.index('L_Shoulder')
        right = sequence.joint_names.index('R_Shoulder')
        self.torso_radius = float(np.median(np.linalg.norm(pos[:, left] - pos[:, right], axis=1))) * .32
        self.head_body = self.tensor(pos[:, sequence.joint_names.index('Head')])
        self.rim = self.tensor(self.rim_points(profile))
        self.base = self.geometry(self.tensor(np.zeros((len(pos), 3, 3))), np.arange(len(pos)))
        # Pick the closest face branch deterministically, including a perfectly
        # edge-on source where abs(dot)'s gradient would otherwise be zero.
        self.face_sign = self.torch.where((self.base[4]*self.net).sum(-1) >= 0, 1., -1.)
        self.base_opening = self.opening(*self.base[:2])
        self.base_clearance = self.clearance(self.base, np.arange(len(pos))).detach()
        self.base_support = self.other - (self.base[1] + self.rotate(self.base[2], self.tensor(profile.shaft * .10)))

    @staticmethod
    def rim_points(profile):
        u = profile.shaft
        v = np.cross(profile.normal, u)
        theta = np.linspace(0, 2*np.pi, 12, endpoint=False)
        rim = profile.head_offset + profile.radius * (np.cos(theta)[:, None]*u + np.sin(theta)[:, None]*v)
        handle = np.linspace(0, 1, 5)[:, None] * profile.head_offset
        disk = np.concatenate((rim, profile.head_offset[None]))
        return np.concatenate((disk + profile.normal*profile.half_thickness,
                               disk - profile.normal*profile.half_thickness, handle))

    def geometry(self, delta, frames):
        q = self.mul(self.exp(delta), self.local[frames])
        shoulder_q = self.mul(self.parent[frames], q[:, 0])
        elbow = self.shoulder[frames] + self.rotate(shoulder_q, self.offsets[0])
        elbow_q = self.mul(shoulder_q, q[:, 1])
        wrist = elbow + self.rotate(elbow_q, self.offsets[1])
        wrist_q = self.mul(elbow_q, q[:, 2])
        head = wrist + self.rotate(wrist_q, self.head_offset)
        normal = self.rotate(wrist_q, self.normal)
        return elbow, wrist, wrist_q, head, normal, q

    def opening(self, elbow, wrist):
        # atan2 form stays stable near a straight elbow.
        a, b = self.shoulder - elbow, wrist - elbow
        return self.torch.atan2(self.torch.linalg.vector_norm(self.torch.cross(a, b, dim=-1), dim=-1),
                                (a*b).sum(-1))

    def clearance(self, geometry, frames):
        torch = self.torch
        elbow, wrist, q, head = geometry[:4]
        points = wrist[:, None] + self.rotate(q[:, None].expand(-1, len(self.rim), -1), self.rim)
        # Also check the moving forearm and hand-side endpoint against torso/head.
        arm = elbow[:, None] + (wrist-elbow)[:, None] * self.tensor([.25, .5, .75, 1])[None, :, None]
        upper_arm = self.shoulder[frames, None] + (elbow-self.shoulder[frames])[:, None] * self.tensor([.25, .5, .75, 1])[None, :, None]
        points = torch.cat((points, arm, upper_arm), dim=1)
        a, b = self.torso_a[frames, None], self.torso_b[frames, None]
        direction = b-a
        t = ((points-a)*direction).sum(-1) / direction.square().sum(-1).clamp_min(1e-12)
        nearest = a + t.clamp(0, 1)[..., None]*direction
        torso = torch.linalg.vector_norm(points-nearest, dim=-1) - self.torso_radius - .015
        head_gap = torch.linalg.vector_norm(points-self.head_body[frames, None], dim=-1) - .11 - .015
        return torch.cat((points[..., 2]-.015, torso, head_gap), dim=1)

    def values(self, delta, frames, full_delta=None):
        torch, s = self.torch, self.settings
        geometry = self.geometry(delta, frames)
        elbow, wrist, q, head, normal, local = geometry
        base = tuple(v[frames] for v in self.base)
        wrist_shift = torch.linalg.vector_norm(wrist-base[1], dim=-1)
        head_shift = torch.linalg.vector_norm(head-base[3], dim=-1)
        opening = self.opening(elbow, wrist) if len(frames) == len(self.shoulder) else self._window_opening(elbow, wrist, frames)
        pose = self.log(local)
        head_budget = torch.where(self.weight[frames] > .5, s.contact_head_displacement_m, s.head_displacement_m)
        norm = torch.linalg.vector_norm(delta, dim=-1)
        # Same event face branch is retained by minimizing rotation change; the
        # objective itself is invariant under swapping the two string-bed faces.
        dot = (normal*self.net).sum(-1)*self.face_sign[frames]
        error = torch.relu(torch.cos(self.cone[frames])-dot)
        objective = (self.weight[frames]*error.square()*30).mean()
        objective = objective + .015*((delta/self.caps[:, None]).square()).mean()
        objective = objective + .03*(wrist_shift/s.wrist_displacement_m).square().mean()
        objective = objective + .01*(head_shift/head_budget).square().mean()
        constraints = [(torch.minimum(pose-self.lower, self.upper-pose).amin(-1)/np.pi).reshape(-1),
                       (1-norm/self.caps).reshape(-1), 1-wrist_shift/s.wrist_displacement_m,
                       1-head_shift/head_budget,
                       1-(opening-self.base_opening[frames]).abs()/np.radians(s.elbow_opening_change_deg)]
        # Preserve the sign of the elbow bending plane (except a singular source).
        src_a = self.shoulder[frames]-base[0]
        src_b = base[1]-base[0]
        source_bend = torch.cross(src_a, src_b, dim=-1)
        bend = torch.cross(self.shoulder[frames]-elbow, wrist-elbow, dim=-1)
        constraints.append((bend*source_bend).sum(-1) / source_bend.square().sum(-1).clamp_min(1e-10))
        clearance = self.clearance(geometry, frames)
        threshold = self.base_clearance[frames].clamp_max(0) - s.penetration_tolerance_m
        # The minimum retains EVERY sampled collision inequality while keeping
        # the dense SLSQP Jacobian small (ground, torso, and head per frame).
        constraints.append(((clearance-threshold).reshape(len(frames), 3, -1).amin(-1)/.1).reshape(-1))
        anchor = wrist + self.rotate(q, self.tensor(self.profile.shaft*.10))
        support_shift = torch.linalg.vector_norm((self.other[frames]-anchor)-self.base_support[frames], dim=-1)
        constraints.append(torch.where(self.support[frames] > 0, 1-support_shift/s.support_hand_change_m,
                                        torch.ones_like(support_shift)))
        if full_delta is not None:
            correction_q = self.exp(full_delta)
            velocity = self.log(self.mul(self.inv(correction_q[:-1]), correction_q[1:])) * self.sequence.fps
            acceleration = (velocity[1:]-velocity[:-1]) * self.sequence.fps
            speed_cap = np.radians(s.correction_speed_deg_s)
            acc_cap = np.radians(s.correction_acceleration_deg_s2)
            constraints.extend([(1-torch.linalg.vector_norm(velocity, dim=-1)/speed_cap).reshape(-1),
                                (1-torch.linalg.vector_norm(acceleration, dim=-1)/acc_cap).reshape(-1)])
            objective = objective + .025*(velocity/speed_cap).square().mean()
            if len(acceleration):
                objective = objective + .025*(acceleration/acc_cap).square().mean()
        return objective, torch.cat([v.reshape(-1) for v in constraints])

    def _window_opening(self, elbow, wrist, frames):
        a, b = self.shoulder[frames]-elbow, wrist-elbow
        return self.torch.atan2(self.torch.linalg.vector_norm(self.torch.cross(a, b, dim=-1), dim=-1), (a*b).sum(-1))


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
    """Return new local quaternions, cached solves, metrics, and an honest report.

    Windows are committed only when every constraint passes. A final independent
    whole-sequence check rejects connected edited intervals that fail after
    stitching. Unchanged infeasible source poses remain explicitly reported.
    """
    import torch
    s = settings or CorrectionSettings()
    sequence.validate()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    pos, _ = sequence.geometry()
    if np.any(abs(pos[:, 0, 1]) < .5) or np.min(pos[:, 0, 1])*np.max(pos[:, 0, 1]) < 0:
        raise ValueError('Player side is ambiguous or crosses the net')
    net = np.array([0., 1. if np.median(pos[:, 0, 1]) < 0 else -1., 0.])
    weight, cone, support, events = attack_envelope(sequence, profile, s, net)
    problem = ArmProblem(sequence, profile, s, weight, cone, support, net, device)
    n = len(pos)
    delta = np.zeros((n, 3, 3))
    candidate = delta.copy()
    candidate_contexts = []
    windows = []
    ids = problem.ids
    aa = Rotation.from_quat(sequence.local_xyzw[:, ids].reshape(-1, 4)).as_rotvec().reshape(n, 3, 3)
    violation = np.maximum(np.maximum(profile.lower-aa, aa-profile.upper), 0).max(axis=(1, 2))
    stride = s.window_frames-s.overlap_frames
    starts = list(range(0, max(1, n-s.window_frames+1), stride))
    if starts[-1] != max(0, n-s.window_frames):
        starts.append(max(0, n-s.window_frames))
    for begin in starts:
        end = min(n, begin+s.window_frames)
        frames = np.arange(begin, end)
        if not np.any(weight[frames] > .01) and not np.any(violation[frames] > 1e-6):
            continue
        # Cubic correction curves reduce variables and have smooth derivatives;
        # constraints are still checked on every actual motion frame.
        knots = np.unique(np.r_[np.arange(0, len(frames), s.knot_spacing_frames), len(frames)-1])
        basis = problem.tensor(CubicSpline(knots, np.eye(len(knots)), axis=0, bc_type='natural')(np.arange(len(frames))))
        # Include two fixed neighbor frames for boundary rate/acceleration checks.
        left, right = max(0, begin-2), min(n, end+2)
        history_left = problem.tensor(delta[left:begin])
        history_right = problem.tensor(delta[end:right])
        last = {}

        def evaluate(x, jacobian=False):
            if 'x' not in last or not np.array_equal(x, last['x']):
                last.clear()
                last['x'] = x.copy()
            def output(z):
                d = (basis @ z.reshape(len(knots), 9)).reshape(-1, 3, 3)
                extended = torch.cat((history_left, d, history_right), 0)
                objective, constraints = problem.values(d, frames, extended)
                return torch.cat((objective[None], constraints))
            if 'values' not in last:
                last['values'] = output(problem.tensor(x)).detach().cpu().numpy()
            if jacobian and 'jacobian' not in last:
                last['jacobian'] = torch.autograd.functional.jacobian(output, problem.tensor(x),
                                                                     vectorize=True).detach().cpu().numpy()
            return last['jacobian'] if jacobian else last['values']

        initial = delta[frames][knots].reshape(-1)
        best_feasible = []

        def remember_feasible(x):
            values = evaluate(x)
            if (np.isfinite(values).all() and values[1:].min() >= -s.constraint_tolerance
                    and (not best_feasible or values[0] < best_feasible[0][0])):
                best_feasible[:] = [(float(values[0]), x.copy())]

        remember_feasible(initial)
        result = minimize(lambda x: evaluate(x)[0], initial, method='SLSQP',
                          jac=lambda x: evaluate(x, True)[0],
                          bounds=[(-cap, cap) for _ in knots for cap in np.repeat(problem.caps.cpu().numpy(), 3)],
                          constraints=[dict(type='ineq', fun=lambda x: evaluate(x)[1:],
                                            jac=lambda x: evaluate(x, True)[1:])],
                          callback=remember_feasible, options=dict(maxiter=s.max_iterations, ftol=1e-8))
        remember_feasible(result.x)
        chosen = best_feasible[0][1] if best_feasible else result.x
        d = (basis.cpu().numpy() @ chosen.reshape(len(knots), 9)).reshape(-1, 3, 3)
        candidate[frames] = d
        minimum = float(np.min(evaluate(chosen)[1:]))
        accepted = bool(np.isfinite(d).all() and minimum >= -s.constraint_tolerance)
        # A constrained solver can stop at a feasible but worse stationary point.
        source_feasible = np.min(evaluate(initial)[1:]) >= -s.constraint_tolerance
        if source_feasible and evaluate(chosen)[0] > evaluate(initial)[0] + 1e-8:
            accepted = False
        if accepted:
            delta[frames] = d
        context = np.zeros((s.window_frames+4, 3, 3))
        extended_candidate = np.concatenate((history_left.cpu().numpy(), d, history_right.cpu().numpy()), axis=0)
        context[:len(extended_candidate)] = extended_candidate
        candidate_contexts.append(context)
        windows.append(dict(start=begin, end=end, context_start=left, context_end=right,
                            accepted=accepted, solver_success=bool(result.success),
                            selected_iterate='best_feasible' if best_feasible else 'last_infeasible',
                            iterations=int(result.nit), message=str(result.message),
                            minimum_constraint=minimum if np.isfinite(minimum) else None,
                            objective=float(evaluate(chosen)[0]) if np.isfinite(evaluate(chosen)[0]) else None))
        if progress is not None:
            progress(windows[-1])

    # Check the FINAL curves together, not just each solver's local view.
    def edited_runs():
        edited = np.linalg.norm(delta, axis=(1, 2)) > 1e-9
        edges = np.flatnonzero(np.diff(np.r_[False, edited, False]))
        return list(zip(edges[::2], edges[1::2]))
    final_rejections = []
    for begin, end in edited_runs():
        frames = np.arange(begin, end)
        _, constraints = problem.values(problem.tensor(delta[frames]), frames,
                                         problem.tensor(delta[max(0, begin-2):min(n, end+2)]))
        minimum = float(constraints.min().detach().cpu())
        if not np.isfinite(minimum) or minimum < -s.constraint_tolerance:
            delta[frames] = 0
            final_rejections.append(dict(start=int(begin), end=int(end), minimum_constraint=minimum if np.isfinite(minimum) else None,
                                         reason='Final stitched constraints failed; retained original interval'))
    output = sequence.local_xyzw.copy()
    changed = np.linalg.norm(delta, axis=-1) > 1e-9
    for k, joint in enumerate(ids):
        frames = np.flatnonzero(changed[:, k])
        if len(frames):
            q = (Rotation.from_rotvec(delta[frames, k]) *
                 Rotation.from_quat(sequence.local_xyzw[frames, joint])).as_quat()
            q *= np.where((q*sequence.local_xyzw[frames, joint]).sum(-1) < 0, -1., 1.)[:, None]
            output[frames, joint] = q
    metrics = correction_metrics(sequence, profile, sequence.local_xyzw, output, weight, cone)
    metrics.update(candidate_correction_rotvec=candidate, support_hand_active=support,
                   window_candidate_with_context=np.asarray(candidate_contexts).reshape(-1, s.window_frames+4, 3, 3))
    report = dict(settings=asdict(s), hand=profile.hand, asset=profile.asset_path,
                  events=events, windows=windows, final_rejections=final_rejections,
                  changed_frames=int(changed.any(1).sum()),
                  joint_limit_frames_before=int((metrics['joint_violation_before_deg'] > .001).sum()),
                  joint_limit_frames_after=int((metrics['joint_violation_after_deg'] > .001).sum()),
                  orientation_source='3D motion kinematics; no ball contact or 3D racket observation',
                  collision_model='Sampled racket/forearm against torso capsule, head sphere, ground; source penetration tolerance',
                  limitations=['Conservative synthetic racket-head path prior',
                               'Kinematic timing is approximate; overhead serves/smashes share a mode',
                               'Collision proxies do not guarantee full mesh self-collision freedom'])
    active = weight > .1
    for label in ('before', 'after'):
        report['active_face_angle_'+label+'_deg'] = float(metrics['face_angle_'+label+'_deg'][active].mean()) if active.any() else None
    return output, metrics, report
