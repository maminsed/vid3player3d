"""Label one grounded player motion using 3D stroke geometry and original video.

Run in the gvhmr environment; no Isaac Gym or training is required. Only the
TennisProject video is decoded. GVHMR supplies cached poses and trim metadata.
MotionLib pickle files must be trusted (as with the other conversion tools).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path
import types

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


ROOT = Path(__file__).resolve().parents[3]
BODY_NAMES = ['Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe', 'R_Hip',
              'R_Knee', 'R_Ankle', 'R_Toe', 'Torso', 'Spine', 'Chest', 'Neck',
              'Head', 'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand',
              'R_Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand']
WRISTS, SHOULDERS, ELBOWS = [17, 22], [15, 20], [16, 21]
DEFAULT_MODEL = ROOT / 'GVHMR/inputs/checkpoints/yolo/yolov8x-seg.pt'
THRESHOLDS = dict(wrist_confidence=.5, detector_confidence=.35,
                  near_mask_height=.12, far_mask_height=.20,
                  separated_wrists_height=.20, min_speed_torso_s=2.,
                  min_excursion_torso=.5, visual_agreement=.80,
                  geometry_agreement=2/3, min_visual_samples=3,
                  shadow_foot_distance_height=.18, shadow_vertical_gap_height=.10,
                  shadow_wrist_margin_height=.05,
                  min_geometry_score=2., min_serve_overhead=.6,
                  min_arm_score_ratio=1.7, strong_serve_score_ratio=2.5,
                  min_reliable_wrist_fraction=.7, max_wrist_speed_torso_s=35.,
                  min_separation_torso=.65, min_separated_fraction=.6)
THRESHOLDS.update(dense_radius_seconds=.6, forward_peak_torso_s=6.,
                  strong_forward_torso_s=10., phase_lookback_seconds=.2,
                  single_arm_separation_shoulders=1.2, max_arm_velocity_cosine=.5,
                  min_extension_degrees=25., min_reach_change_torso=.1,
                  overhead_above_head_torso=.25, overhead_drop_torso=.7,
                  strong_stroke_extension_degrees=35., strong_stroke_reach_torso=.2,
                  strong_stroke_horizontal_torso=2., strong_stroke_separation_shoulders=1.5,
                  strong_stroke_max_cosine=.25, strong_stroke_duration_seconds=.1)
THRESHOLDS.update(extension_search_seconds=.4, extension_after_attack_seconds=.067,
                  max_extension_recovery_degrees=25.)


class MotionRecord:
    """Read serialized tensor attributes without importing simulator modules."""


class MotionUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.endswith('embodied_pose.utils.motion_lib') and name == 'MotionLib':
            return MotionRecord
        return super().find_class(module, name)


def load_motion(directory):
    import torch
    reader = types.ModuleType('motion_record_pickle')
    reader.Unpickler = MotionUnpickler
    reader.load = pickle.load
    files = sorted(directory.glob('mlib_part_*.pth'))
    if len(files) != 1:
        raise ValueError('Expected exactly one mlib_part_*.pth for one video')
    motion = torch.load(files[0], map_location='cpu', pickle_module=reader,
                        weights_only=False)
    if len(motion._motion_seq_names) != 1:
        raise ValueError('Input must contain exactly one player sequence')
    positions = motion.gts.detach().cpu().numpy().astype(float)
    count = int(motion._motion_num_frames[0])
    if positions.shape != (count, 24, 3) or count < 5 or not np.isfinite(positions).all():
        raise ValueError('Expected at least five finite frames in 24-body SMPL MuJoCo order')
    fps = float(motion._motion_fps[0])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Motion FPS must be positive')
    return positions, fps, str(motion._motion_seq_names[0]), files[0]


def resolve_inputs(args, count, fps, sequence):
    import torch
    import yaml
    import cv2
    metadata_path = args.video / 'args.yml'
    metadata = yaml.safe_load(metadata_path.read_text())
    clip = args.video.name
    directory = args.gvhmr_dir / clip
    if (args.gvhmr_dir / '0_input_video.json').exists():
        directory = args.gvhmr_dir
    source = json.loads((directory / '0_input_video.json').read_text())['source']
    start, end = int(source['start_frame']), int(source['end_frame'])
    if (end - start != count or not np.isclose(source['fps'], fps)
            or metadata['sequence_name'] != sequence
            or metadata['source']['start_frame'] != start
            or metadata['source']['end_frame'] != end):
        raise ValueError('Motion, correction metadata and GVHMR frame ranges disagree')
    if metadata.get('coordinate_system', {}).get('z') != 'up':
        raise ValueError('3D geometry requires grounded Z-up motion')
    pose_path = directory / 'preprocess/vitpose_raw.pt'
    if not pose_path.exists():
        raise FileNotFoundError('Raw wrist confidence is required: ' + str(pose_path))
    pose = torch.load(pose_path, map_location='cpu', weights_only=False).numpy()
    boxes = torch.load(directory / 'preprocess/bbx.pt', map_location='cpu',
                       weights_only=False)['bbx_xyxy'].numpy()
    if pose.shape != (count, 17, 3) or boxes.shape != (count, 4):
        raise ValueError('Cached player boxes/poses do not align with the motion')
    if not np.isfinite(pose).all() or not np.isfinite(boxes).all():
        raise ValueError('Cached player boxes/poses contain nonfinite values')
    csv_path = args.tp_dir / (clip + '.csv')
    with csv_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    selected = {int(row['global_frame']): row for row in rows
                if start <= int(row['global_frame']) < end}
    if set(selected) != set(range(start, end)):
        raise ValueError('TP CSV must contain every requested source frame exactly once')
    if len([row for row in rows if start <= int(row['global_frame']) < end]) != count:
        raise ValueError('Duplicate global_frame values in TP CSV')
    video_path = args.higher_res_dir / (clip + '.mp4')
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError('Cannot open high-resolution source video: ' + str(video_path))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    # extraction_pipeline.sh copies chopped_2 unchanged before applying this trim.
    # global_frame indexes that full-resolution original; local_frame indexes the
    # TP rendered video and must NOT be used to seek the high-resolution source.
    video_frames = np.arange(start, end)
    csv_local_frames = np.array([int(selected[i]['local_frame']) for i in range(start, end)])
    if (width <= 0 or height <= 0 or not np.isclose(video_fps, fps)
            or np.any(np.diff(video_frames) != 1) or video_frames[0] < 0
            or video_frames[-1] >= frame_count):
        raise ValueError('High-resolution video frame range/dimensions/FPS disagree with source metadata')
    original_size = np.asarray(metadata['input_video_size'], dtype=float)
    if original_size.shape != (2,) or np.any(original_size <= 0):
        raise ValueError('Correction input_video_size must describe the cached pose pixels')
    scale = np.array([width, height]) / original_size
    if not np.isclose(scale[0], scale[1], rtol=.01):
        raise ValueError('Source video aspect ratio differs from cached pose image; cropping needs an explicit transform')
    pose = pose.copy()
    pose[..., :2] *= scale
    boxes = boxes * np.tile(scale, 2)
    if np.any(boxes[:, 3] <= boxes[:, 1]) or np.any(boxes[:, 2] <= boxes[:, 0]):
        raise ValueError('Invalid player boxes')
    ball = np.full((count, 2), np.nan)
    for t, i in enumerate(range(start, end)):
        for axis, key in enumerate(('x_ball', 'y_ball')):
            try:
                ball[t, axis] = float(selected[i][key])
            except (ValueError, KeyError, TypeError):
                pass
    return dict(video_path=video_path, video_frames=video_frames, source=source,
                pose=pose, boxes=boxes, width=width, height=height,
                csv_path=csv_path, pose_path=pose_path, ball_csv_pixels=ball,
                gvhmr_directory=directory, pose_to_video_scale=scale,
                csv_local_frames=csv_local_frames,
                court_aligned=(metadata.get('xy_enabled') is True
                               and metadata['coordinate_system'].get('y') == 'toward far baseline'))


def motion_features(positions, fps, court_aligned=False):
    """Torso coordinates preserve anatomical left/right and remove body yaw."""
    smooth = gaussian_filter1d(positions, sigma=max(.5, fps * .04), axis=0, mode='nearest')
    torso = np.linalg.norm(smooth[:, 11] - smooth[:, 0], axis=-1)
    scale = float(np.median(torso))
    if not .1 < scale < 1.5:
        raise ValueError('Implausible torso length; check joint order and units')
    lateral = smooth[:, 20] - smooth[:, 15]
    lateral[:, 2] = 0
    lateral /= np.maximum(np.linalg.norm(lateral, axis=-1, keepdims=True), 1e-8)
    up = np.broadcast_to([0., 0., 1.], lateral.shape)
    forward = np.cross(up, lateral)
    basis = np.stack([lateral, forward, up], axis=-1)
    relative = (smooth[:, WRISTS] - smooth[:, SHOULDERS]) / scale
    local = np.einsum('thj,tjk->thk', relative, basis)
    velocity = np.gradient(local, 1 / fps, axis=0)
    speed = np.linalg.norm(velocity, axis=-1)
    wrist_separation = np.linalg.norm(smooth[:, WRISTS[0]] - smooth[:, WRISTS[1]], axis=-1) / scale
    a = smooth[:, SHOULDERS] - smooth[:, ELBOWS]
    b = smooth[:, WRISTS] - smooth[:, ELBOWS]
    elbow_angle = np.arccos(np.clip(np.sum(a*b, axis=-1) /
                                  np.maximum(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1), 1e-8), -1, 1))
    pelvis = (smooth[:, WRISTS] - smooth[:, 0, None]) / scale
    pelvis_velocity = np.gradient(pelvis, 1 / fps, axis=0)
    wrist_velocity_cosine = np.sum(pelvis_velocity[:, 0]*pelvis_velocity[:, 1], axis=-1) / np.maximum(
        np.linalg.norm(pelvis_velocity[:, 0], axis=-1)*np.linalg.norm(pelvis_velocity[:, 1], axis=-1), 1e-8)
    shoulder_width = np.maximum(np.linalg.norm(smooth[:, 20]-smooth[:, 15], axis=-1), 1e-8)
    return dict(joints_xyz_m=positions, wrists_torso=local, wrist_speed_torso_s=speed,
                wrist_vertical_speed_torso_s=velocity[..., 2],
                wrist_separation_torso=wrist_separation,
                elbow_angle_degrees=np.rad2deg(elbow_angle), torso_length_m=np.array(scale),
                court_aligned=np.array(court_aligned), wrists_pelvis=pelvis,
                wrist_velocity_pelvis=pelvis_velocity,
                wrist_height_above_head_torso=(smooth[:, WRISTS, 2]-smooth[:, 13, None, 2])/scale,
                arm_reach_torso=np.linalg.norm(relative, axis=-1),
                wrist_separation_shoulders=wrist_separation*scale/shoulder_width,
                arm_velocity_cosine=wrist_velocity_cosine)


def stroke_events(features, fps):
    """Heuristic event hypotheses, not trained stroke-type annotations.

    Serve evidence requires overhead reach and a rapid subsequent descent.
    Groundstroke evidence requires a separated, predominantly single-arm swing.
    Tosses and two-handed backhands are intentionally difficult to accept alone.
    """
    if bool(features.get('court_aligned', False)):
        return court_stroke_events(features, fps)
    local, speed = features['wrists_torso'], features['wrist_speed_torso_s']
    separation = features['wrist_separation_torso']
    peaks, _ = find_peaks(speed.max(1), height=THRESHOLDS['min_speed_torso_s'],
                          distance=max(1, int(.6*fps)), prominence=1.)
    events = []
    n = len(local)
    for peak in peaks:
        lo, hi = max(0, peak-round(.35*fps)), min(n, peak+round(.45*fps)+1)
        s = np.percentile(speed[lo:hi], 90, axis=0)
        excursion = np.linalg.norm(np.ptp(local[lo:hi], axis=0), axis=-1)
        top = np.max(local[lo:peak+1, :, 2], axis=0)
        later = np.min(local[peak:hi, :, 2], axis=0)
        drop = np.maximum(top-later, 0)
        overhead = np.clip((top-.35)/.8, 0, 1)
        serve_score = s * overhead * np.clip(drop/.8, 0, 1)
        # Two wrists moving together must not become a handedness vote.
        separated = float(np.mean(separation[lo:hi] > THRESHOLDS['min_separation_torso']))
        ground_score = s * np.clip(excursion, 0, 1) * separated
        serve = bool(serve_score.max() >= THRESHOLDS['min_geometry_score']
                     and np.max(top) > THRESHOLDS['min_serve_overhead'])
        scores = serve_score if serve else ground_score
        hand = int(np.argmax(scores))
        other = 1-hand
        ratio = float(scores[hand] / max(scores[other], .25))
        valid = (excursion[hand] >= THRESHOLDS['min_excursion_torso']
                 and scores[hand] >= THRESHOLDS['min_geometry_score']
                 and ratio >= THRESHOLDS['min_arm_score_ratio']
                 and speed[lo:hi].max() < THRESHOLDS['max_wrist_speed_torso_s'])
        events.append(dict(start=int(lo), end=int(hi), peak=int(peak),
                           kind='serve_like' if serve else 'groundstroke_like',
                           hand=hand if valid else -1, geometry_scores=scores.tolist(),
                           score_ratio=ratio, excursion=excursion.tolist(),
                           overhead_height=top.tolist(), downward_excursion=drop.tolist(),
                           separated_fraction=separated))
    # Split adjacent windows at the midpoint so a frame contributes to one stroke.
    for previous, following in zip(events, events[1:]):
        if previous['end'] > following['start']:
            midpoint = (previous['peak'] + following['peak']) // 2
            previous['end'] = midpoint
            following['start'] = midpoint
    return events


def extension_phase(elbow, reach, start, attack, end, fps):
    """Largest ordered elbow opening near the attack, with reach from that phase.

    Both measurements share a loading frame. Reach may peak before the elbow;
    neither is required to peak at maximum forward wrist velocity.
    """
    lo = max(start, attack-round(THRESHOLDS['extension_search_seconds']*fps))
    hi = min(end, attack+round(THRESHOLDS['extension_after_attack_seconds']*fps)+1)
    loaded = lo
    best_start, best_end, opening = lo, lo, 0.
    for t in range(lo+1, hi):
        gain = float(elbow[t]-elbow[loaded])
        if gain > opening:
            best_start, best_end, opening = loaded, t, gain
        if t <= attack and elbow[t] < elbow[loaded]:
            loaded = t
    reach_peak = best_start+int(np.argmax(reach[best_start:best_end+1]))
    return dict(elbow_extension=opening,
                reach_change=float(reach[reach_peak]-reach[best_start]),
                elbow_recovery_degrees=float(max(0., elbow[best_end]-elbow[attack])) if best_end <= attack else 0.,
                extension_start_frame=int(best_start), extension_peak_frame=int(best_end),
                reach_peak_frame=int(reach_peak))


def court_stroke_events(features, fps):
    """Score ordered arm phases in court axes; +Y is toward the net for this player.

    A toss is supporting evidence, never a requirement for an overhead stroke.
    Short, pelvis-relative trajectories retain shoulder turn but remove running.
    """
    speed = features['wrist_speed_torso_s']
    velocity = features['wrist_velocity_pelvis']
    forward = velocity[..., 1]
    n = len(speed)
    motion_peaks, _ = find_peaks(speed.max(1), height=2., prominence=1.,
                                 distance=max(1, round(.6*fps)))
    forward_peaks, _ = find_peaks(forward.max(1), height=THRESHOLDS['forward_peak_torso_s'],
                                  prominence=3., distance=max(1, round(.45*fps)))
    # Nearby arm peaks describe phases of one movement, not independent votes.
    peaks = []
    for peak in sorted(set(motion_peaks.tolist()+forward_peaks.tolist())):
        if peaks and peak-peaks[-1] < round(.45*fps):
            if forward[peak].max() > forward[peaks[-1]].max():
                peaks[-1] = peak
        else:
            peaks.append(peak)
    radius = round(THRESHOLDS['dense_radius_seconds']*fps)
    events = []
    for i, peak in enumerate(peaks):
        lo, hi = max(0, peak-radius), min(n, peak+radius+1)
        if i:
            lo = max(lo, (peaks[i-1]+peak)//2)
        if i+1 < len(peaks):
            hi = min(hi, (peak+peaks[i+1])//2)
        # All summaries use final, disjoint event bounds.
        local = features['wrists_torso'][lo:hi]
        excursion = np.linalg.norm(np.ptp(local, axis=0), axis=-1)
        scores, support, overhead, toss, phase_frames, strong_ground = [], [], [], [], [], []
        reasons, phase_metrics = [], []
        for hand in range(2):
            attack_lo, attack_hi = max(lo, peak-round(.2*fps)), min(hi, peak+round(.2*fps)+1)
            attack = attack_lo+int(np.argmax(forward[attack_lo:attack_hi, hand]))
            before = max(lo, attack-round(THRESHOLDS['phase_lookback_seconds']*fps))
            after = min(hi, attack+round(.35*fps)+1)
            phase_radius = max(1, round(.067*fps))
            nearby = slice(max(lo, attack-phase_radius), min(hi, attack+phase_radius+1))
            net_speed = float(forward[attack, hand])
            other_speed = float(forward[attack, 1-hand])
            endpoint_extension = float(features['elbow_angle_degrees'][attack, hand]
                                       - features['elbow_angle_degrees'][before, hand])
            phase = extension_phase(features['elbow_angle_degrees'][:, hand],
                                    features['arm_reach_torso'][:, hand], lo, attack, hi, fps)
            extension, reach = phase['elbow_extension'], phase['reach_change']
            horizontal = float(np.linalg.norm(np.ptp(features['wrists_pelvis'][before:after, hand, :2], axis=0)))
            separation = float(features['wrist_separation_shoulders'][attack])
            cosine = float(np.mean(features['arm_velocity_cosine'][nearby]))
            head = features['wrist_height_above_head_torso'][:, hand]
            height = float(head[attack])
            drop = float(head[attack]-np.min(head[attack:after]))
            single = (separation >= THRESHOLDS['single_arm_separation_shoulders']
                      and cosine < THRESHOLDS['max_arm_velocity_cosine']
                      and other_speed < .5*max(net_speed, 0.))
            retained_extension = phase['elbow_recovery_degrees'] <= THRESHOLDS['max_extension_recovery_degrees']
            extending = (extension >= THRESHOLDS['min_extension_degrees']
                         and reach >= THRESHOLDS['min_reach_change_torso'] and retained_extension)
            sweeping = (net_speed >= THRESHOLDS['strong_forward_torso_s'] and horizontal >= 1.5
                        and endpoint_extension > -15.)
            overhead_hand = (height >= THRESHOLDS['overhead_above_head_torso']
                             and drop >= THRESHOLDS['overhead_drop_torso']
                             and extension >= 20. and retained_extension)
            valid = (net_speed >= THRESHOLDS['forward_peak_torso_s'] and single
                     and (extending or sweeping or overhead_hand)
                     and speed[lo:hi].max() < THRESHOLDS['max_wrist_speed_torso_s'])
            # Earlier raised opposite arm boosts an overhead, including a toss
            # already raised at the clip boundary. It is not needed for a smash.
            earlier_lo = max(0, attack-round(.9*fps))
            earlier_hi = max(earlier_lo, attack-round(.1*fps))
            earlier = features['wrist_height_above_head_torso'][earlier_lo:earlier_hi, 1-hand]
            toss_bonus = bool(overhead_hand and len(earlier) and earlier.max() >= .4
                              and features['wrist_height_above_head_torso'][attack, 1-hand] < earlier.max()-.5)
            score = max(net_speed, 0.)*(1.+.5*np.clip(extension/60., 0., 1.))
            score *= 1.25 if toss_bonus else 1.
            sustained = (forward[nearby, hand] >= .6*max(net_speed, 0.)) & (
                forward[nearby, 1-hand] < .5*forward[nearby, hand])
            edges = np.diff(np.r_[False, sustained, False].astype(int))
            support_frames = int((np.flatnonzero(edges == -1)-np.flatnonzero(edges == 1)).max(initial=0))
            strong_ground.append(bool(valid and not overhead_hand
                and retained_extension
                and net_speed >= THRESHOLDS['strong_forward_torso_s']
                and extension >= THRESHOLDS['strong_stroke_extension_degrees']
                and reach >= THRESHOLDS['strong_stroke_reach_torso']
                and horizontal >= THRESHOLDS['strong_stroke_horizontal_torso']
                and separation >= THRESHOLDS['strong_stroke_separation_shoulders']
                and cosine <= THRESHOLDS['strong_stroke_max_cosine']
                and support_frames >= max(2, round(THRESHOLDS['strong_stroke_duration_seconds']*fps))))
            scores.append(float(score) if valid else 0.)
            # Visual support can rescue a weaker sweep, but not mere carrying.
            support.append(bool(single and net_speed >= 4. and horizontal >= .8
                                and (endpoint_extension > -15. or extending or overhead_hand)))
            overhead.append(bool(overhead_hand)); toss.append(toss_bonus); phase_frames.append(attack)
            failed = []
            if net_speed < THRESHOLDS['forward_peak_torso_s']:
                failed.append('weak forward swing')
            if not single:
                failed.append('wrists together / arms moving together / other arm also forward')
            if not (extending or sweeping or overhead_hand):
                failed.append('no extension or strong sweep phase')
                if not retained_extension:
                    failed.append('arm already folded after extension phase')
            if speed[lo:hi].max() >= THRESHOLDS['max_wrist_speed_torso_s']:
                failed.append('implausible reconstructed speed')
            reasons.append(failed)
            phase_metrics.append(dict(phase, forward_speed=net_speed, other_forward_speed=other_speed,
                                      elbow_change_at_attack=endpoint_extension,
                                      horizontal_excursion=horizontal, separation_shoulders=separation,
                                      velocity_cosine=cosine, above_head=height, overhead_drop=drop,
                                      forward_support_frames=support_frames))
        winner = int(np.argmax(scores))
        ratio = float(scores[winner]/max(scores[1-winner], .25))
        hand = winner if scores[winner] > 0 and ratio >= THRESHOLDS['min_arm_score_ratio'] else -1
        is_overhead = hand >= 0 and overhead[hand]
        events.append(dict(start=int(lo), end=int(hi), peak=int(peak),
                           kind='serve_like' if is_overhead else 'groundstroke_like',
                           hand=hand, geometry_scores=scores, score_ratio=ratio,
                           excursion=excursion.tolist(), overhead_height=np.max(local[..., 2], axis=0).tolist(),
                           downward_excursion=np.ptp(local[..., 2], axis=0).tolist(),
                           separated_fraction=float(np.mean(features['wrist_separation_torso'][lo:hi] > .65)),
                           phase_geometry=True, stroke_support=support, overhead_hands=overhead,
                           toss_support=toss, attack_frames=phase_frames, phase_metrics=phase_metrics,
                           geometry_rejections=reasons,
                           strong_groundstroke=bool(hand >= 0 and strong_ground[hand]),
                           strong_overhead=bool(is_overhead and (toss[hand]
                               or (phase_metrics[hand]['elbow_extension'] >= 35.
                                   and phase_metrics[hand]['overhead_drop'] >= 1.)))))
    return events


def visual_sample_frames(count, events, fps, stride):
    """Sparse coverage plus every previously unchecked frame near a candidate."""
    selected = np.zeros(count, dtype=bool)
    selected[::stride] = True
    radius = round(THRESHOLDS['dense_radius_seconds']*fps)
    for event in events:
        selected[max(0, event['peak']-radius):min(count, event['peak']+radius+1)] = True
    return np.flatnonzero(selected)


def shadow_candidates(polygons, pose, height):
    """Reject a lower foot-adjacent duplicate only with an upper wrist-adjacent racket."""
    import cv2
    rejected = np.zeros(len(polygons), dtype=bool)
    if len(polygons) != 2 or any(len(p) < 3 for p in polygons):
        return rejected
    centers = [np.asarray(p).mean(0) for p in polygons]
    lower = int(centers[1][1] > centers[0][1])
    upper = 1-lower
    if centers[lower][1]-centers[upper][1] < THRESHOLDS['shadow_vertical_gap_height']*height:
        return rejected
    def distance(polygon, points):
        contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
        return min(max(0., -cv2.pointPolygonTest(contour, tuple(map(float, p)), True)) for p in points)/height
    feet = pose[[15, 16]]
    feet = feet[feet[:, 2] >= THRESHOLDS['wrist_confidence'], :2]
    wrists = pose[[9, 10]]
    wrists = wrists[wrists[:, 2] >= THRESHOLDS['wrist_confidence'], :2]
    if not len(feet) or not len(wrists):
        return rejected
    if (distance(polygons[lower], feet) <= THRESHOLDS['shadow_foot_distance_height']
            and distance(polygons[upper], wrists) < THRESHOLDS['near_mask_height']
            and distance(polygons[lower], wrists) >= distance(polygons[upper], wrists)
                + THRESHOLDS['shadow_wrist_margin_height']):
        rejected[lower] = True
    return rejected


def mask_observation(polygons, confidences, wrists, height):
    """Associate the target's wrists with one racket mask in source-video pixels.

    Returns an apparent proximity count, not a verified count of gripping hands.
    Competing target-adjacent rackets are ambiguous rather than nearest-wins.
    """
    import cv2
    candidates = []
    for polygon, confidence in zip(polygons, confidences):
        contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
        if len(contour) < 3:
            continue
        distances = np.array([max(0., -cv2.pointPolygonTest(contour, tuple(map(float, w)), True))
                              for w in wrists]) / height
        if distances.min() < THRESHOLDS['near_mask_height']:
            candidates.append((distances, float(confidence), contour[:, 0]))
    if len(candidates) != 1:
        return None
    distances, confidence, polygon = candidates[0]
    near = distances < THRESHOLDS['near_mask_height']
    hand = int(np.argmin(distances))
    valid = (near.sum() == 1 and distances[1-hand] > THRESHOLDS['far_mask_height']
             and np.linalg.norm(wrists[0]-wrists[1])/height > THRESHOLDS['separated_wrists_height'])
    return dict(distances=distances, confidence=confidence, polygon=polygon,
                nearby_hand_count=int(near.sum()), hand=hand if valid else -1)


def visual_evidence(inputs, events, args):
    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(args.cpu_threads)
    model = YOLO(str(args.checkpoint))
    if model.task != 'segment':
        raise ValueError('--checkpoint must be an instance segmentation checkpoint (e.g. yolov8x-seg.pt)')
    racket_ids = [i for i, name in model.names.items() if name == 'tennis racket']
    if len(racket_ids) != 1:
        raise ValueError('Checkpoint does not contain exactly one tennis racket class')
    n = len(inputs['pose'])
    active = np.zeros(n, dtype=bool)
    for event in events:
        active[event['start']:event['end']] = True
    samples = visual_sample_frames(n, events, float(inputs['source']['fps']), args.sample_stride)
    arrays = dict(visual_sampled=np.zeros(n, bool), visual_active=active,
                  racket_distances_player_height=np.full((n, 2), np.nan),
                  racket_detection_confidence=np.full(n, np.nan),
                  racket_box_video_pixels=np.full((n, 4), np.nan),
                  nearby_hand_count=np.full(n, -1, dtype=np.int8),
                  visual_hand=np.full(n, -1, dtype=np.int8),
                  racket_candidate_count=np.zeros(n, dtype=np.int16))
    polygon_values, polygon_frames, polygon_offsets = [], [], [0]
    candidate_confidences = []
    candidate_shadow = []
    cap = cv2.VideoCapture(str(inputs['video_path']))
    try:
        # Sequential decode: no full-video buffer, and no codec seek ambiguity.
        wanted = dict(zip(inputs['video_frames'][samples].tolist(), samples.tolist()))
        final = int(inputs['video_frames'][samples[-1]])
        for source_frame in range(final+1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'High-resolution video ended before frame {source_frame}')
            if source_frame not in wanted:
                continue
            t = wanted[source_frame]
            arrays['visual_sampled'][t] = True
            processed = np.count_nonzero(arrays['visual_sampled'])
            if processed % 20 == 0:
                print(f'Processed {processed}/{len(samples)} sampled source frames', flush=True)
            box = inputs['boxes'][t]
            height = box[3]-box[1]
            # Include a full arm/racket reach outside the body tracking box.
            x0 = max(0, int(box[0]-.65*height))
            x1 = min(frame.shape[1], int(box[2]+.65*height))
            y0 = max(0, int(box[1]-.65*height))
            y1 = min(frame.shape[0], int(box[3]+.25*height))
            if x1 <= x0 or y1 <= y0:
                continue
            result = model.predict(frame[y0:y1, x0:x1], classes=racket_ids,
                                   conf=THRESHOLDS['detector_confidence'], imgsz=args.imgsz,
                                   device=args.device, retina_masks=True, verbose=False)[0]
            arrays['racket_candidate_count'][t] = len(result.boxes)
            if result.masks is None:
                continue
            polygons = [p + [x0, y0] for p in result.masks.xy]
            # Preserve all detections (including rejected ones) as ragged numeric arrays.
            confidences = result.boxes.conf.cpu().numpy()
            rejected = shadow_candidates(polygons, inputs['pose'][t], height)
            for polygon, confidence, shadow in zip(polygons, confidences, rejected):
                polygon_values.extend(polygon.tolist())
                polygon_frames.append(t)
                candidate_confidences.append(float(confidence))
                candidate_shadow.append(bool(shadow))
                polygon_offsets.append(len(polygon_values))
            observation = mask_observation([p for p, drop in zip(polygons, rejected) if not drop], confidences[~rejected],
                                           inputs['pose'][t, [9, 10], :2], height)
            if observation is None:
                continue
            polygon = observation['polygon']
            arrays['racket_box_video_pixels'][t] = np.r_[polygon.min(0), polygon.max(0)]
            arrays['racket_distances_player_height'][t] = observation['distances']
            arrays['racket_detection_confidence'][t] = observation['confidence']
            arrays['nearby_hand_count'][t] = observation['nearby_hand_count']
            if np.min(inputs['pose'][t, [9, 10], 2]) >= THRESHOLDS['wrist_confidence']:
                arrays['visual_hand'][t] = observation['hand']
    finally:
        cap.release()
    arrays.update(racket_polygon_xy=np.asarray(polygon_values, dtype=np.float32).reshape(-1, 2),
                  racket_polygon_frame=np.asarray(polygon_frames, dtype=np.int32),
                  racket_candidate_confidence=np.asarray(candidate_confidences, dtype=np.float32),
                  racket_candidate_shadow_rejected=np.asarray(candidate_shadow, dtype=bool),
                  racket_polygon_offsets=np.asarray(polygon_offsets, dtype=np.int64))
    arrays['visual_track_id'] = racket_tracks(arrays, inputs['boxes'], float(inputs['source']['fps']))
    return arrays, dict(task=model.task, names=model.names,
                        ultralytics_version=__import__('ultralytics').__version__)


def racket_tracks(arrays, boxes, fps):
    """Link nearby measured masks in player-relative pixels, without inventing observations."""
    ids = np.full(len(boxes), -1, dtype=np.int32)
    last, track, previous = -1, -1, None
    for t in np.flatnonzero(np.isfinite(arrays['racket_box_video_pixels'][:, 0])):
        height = boxes[t, 3]-boxes[t, 1]
        mask_box = arrays['racket_box_video_pixels'][t]
        center = ((mask_box[:2]+mask_box[2:])/2-(boxes[t, :2]+boxes[t, 2:])/2)/height
        if last < 0 or t-last > round(.2*fps) or np.linalg.norm(center-previous) > .75:
            track += 1
        ids[t] = track
        last, previous = t, center
    return ids


def decide_phases(events, arrays, pose, fps):
    """Vote from stroke phases, independently of whether the racket was detected."""
    votes = np.zeros(2)
    visual_hands = set()
    conflict = False
    visual_total = 0
    for event in events:
        lo, hi = event['start'], event['end']
        labels = arrays['visual_hand'][lo:hi]
        quality = np.nan_to_num(arrays['racket_detection_confidence'][lo:hi])*pose[lo:hi, [9, 10], 2].min(1)
        counts = np.array([(labels == h).sum() for h in range(2)])
        weights = np.array([quality[labels == h].sum() for h in range(2)])
        visual_total += int(counts.sum())
        visual = int(weights.argmax()) if weights.sum() else -1
        agreement = float(weights.max()/weights.sum()) if weights.sum() else 0.
        if visual >= 0 and (counts[visual] < THRESHOLDS['min_visual_samples']
                            or agreement < THRESHOLDS['visual_agreement']):
            visual = -1
        # A track measures holding; only a corresponding stroke phase can vote.
        visual_stroke = visual >= 0 and event['stroke_support'][visual]
        geometry = event['hand']
        supported = visual_stroke and (geometry == visual or geometry < 0)
        hand, weight, evidence = -1, 0., 'none'
        if visual_stroke and geometry >= 0 and visual != geometry:
            conflict, evidence = True, 'conflict'
        elif visual_stroke:
            hand, weight = visual, 1. if supported else .75
            evidence = 'visual_and_geometry' if supported else 'visual'
            visual_hands.add(hand)
        elif geometry >= 0:
            hand, weight = geometry, .75 if event['strong_overhead'] or event['strong_groundstroke'] else .5
            evidence = 'serve_geometry' if event['kind'] == 'serve_like' else 'stroke_geometry'
        if hand >= 0:
            votes[hand] += weight
        event.update(visual_hand=visual, visual_sample_counts=counts.tolist(), visual_agreement=agreement,
                     visual_is_stroke=bool(visual_stroke), geometry_corroborates_visual=bool(supported),
                     wrist_reliable_fraction=float(np.mean(pose[lo:hi, [9, 10], 2].min(1) >= .5)),
                     evidence=evidence, final_hand=hand, vote_weight=weight)
    total = float(votes.sum())
    winner = int(votes.argmax())
    agreement = float(votes[winner]/total) if total else 0.
    accepted = [e for e in events if e['final_hand'] == winner]
    enough = (len(accepted) >= 2 or any(e['evidence'] == 'visual_and_geometry'
              or ((e['strong_overhead'] or e['strong_groundstroke']) and e['hand'] == winner) for e in accepted))
    if conflict or len(visual_hands) > 1 or (visual_hands and winner not in visual_hands):
        label, reason = 'unknown', 'conflicting_evidence'
    elif total and enough and agreement+1e-12 >= THRESHOLDS['geometry_agreement']:
        label, reason = ['left', 'right'][winner], 'accepted'
    else:
        label, reason = 'unknown', 'insufficient_stroke_evidence'
    return dict(handedness=label, reason=reason, agreement=agreement,
                evidence_weights_left_right=votes.tolist(), accepted_events=int(sum(e['final_hand'] >= 0 for e in events)),
                visual_observations_in_event_windows=visual_total, agreement_is_calibrated_probability=False)


def decide(events, arrays, pose, fps):
    """Bound each stroke's contribution; never count correlated frames as trials."""
    if events and all(e.get('phase_geometry', False) for e in events):
        return decide_phases(events, arrays, pose, fps)
    votes = np.zeros(2)
    visual_total = 0
    visual_hands = set()
    internal_conflict = False
    for event in events:
        lo, hi = event['start'], event['end']
        labels = arrays['visual_hand'][lo:hi]
        quality = np.nan_to_num(arrays['racket_detection_confidence'][lo:hi])
        quality *= pose[lo:hi, [9, 10], 2].min(1)
        weights = np.array([quality[labels == h].sum() for h in range(2)])
        counts = np.array([(labels == h).sum() for h in range(2)])
        visual_total += int(counts.sum())
        visual = -1
        agreement = 0.
        if weights.sum() > 0:
            visual = int(np.argmax(weights))
            agreement = float(weights[visual]/weights.sum())
            if counts[visual] < THRESHOLDS['min_visual_samples'] or agreement < THRESHOLDS['visual_agreement']:
                visual = -1
        geometry = event['hand']
        # Pose quality protects geometry-only fallback from uncertain arm labels.
        reliable = float(np.mean(pose[lo:hi, [9, 10], 2].min(1) >= .5))
        supported = geometry == visual and visual >= 0
        if visual >= 0 and 'geometry_scores' in event:
            # The non-racket arm can be faster during balance/toss/follow-through.
            supported = (event['geometry_scores'][visual] >= THRESHOLDS['min_geometry_score']
                         and event['excursion'][visual] >= THRESHOLDS['min_excursion_torso']
                         and (event['kind'] == 'serve_like' or event['separated_fraction'] >= THRESHOLDS['min_separated_fraction']))
        event['geometry_corroborates_visual'] = bool(supported)
        evidence = 'none'
        hand, weight = -1, 0.
        if (visual >= 0 and geometry >= 0 and visual != geometry and not supported
                and event['kind'] == 'serve_like'
                and event['score_ratio'] >= THRESHOLDS['strong_serve_score_ratio']
                and reliable >= THRESHOLDS['min_reliable_wrist_fraction']):
            evidence = 'conflict'
            internal_conflict = True
        elif visual >= 0:
            hand = visual
            weight = 1. if supported else .75
            evidence = 'visual_and_geometry' if supported else 'visual'
        elif (geometry >= 0 and event['kind'] == 'serve_like'
              and event['score_ratio'] >= THRESHOLDS['strong_serve_score_ratio']
              and reliable >= THRESHOLDS['min_reliable_wrist_fraction']):
            # Ordinary single-arm swings alone can also be a non-dominant arm gesture.
            hand, weight, evidence = geometry, .5, 'serve_geometry'
        if hand >= 0:
            votes[hand] += weight
            if evidence in ('visual', 'visual_and_geometry'):
                visual_hands.add(hand)
        event.update(visual_hand=visual, visual_sample_counts=counts.tolist(),
                     visual_agreement=agreement, wrist_reliable_fraction=reliable,
                     evidence=evidence, final_hand=hand, vote_weight=weight)
    total = float(votes.sum())
    agreement = float(votes.max()/total) if total else 0.
    accepted = [e for e in events if e['final_hand'] >= 0]
    corroborated = any(e['evidence'] == 'visual_and_geometry' for e in accepted)
    # One serve/stroke can suffice if visual and geometry independently agree.
    enough = corroborated or len(accepted) >= 2
    winner = int(votes.argmax())
    if (internal_conflict or len(visual_hands) > 1
            or (visual_hands and winner not in visual_hands)
            or (total > 0 and np.isclose(votes[0], votes[1]))):
        label, reason = 'unknown', 'conflicting_evidence'
    elif total and enough and agreement + 1e-12 >= THRESHOLDS['geometry_agreement']:
        label, reason = ['left', 'right'][int(votes.argmax())], 'accepted'
    else:
        label, reason = 'unknown', 'insufficient_stroke_evidence'
    if reason == 'insufficient_stroke_evidence' and not arrays.get('racket_candidate_count', np.ones(1)).any():
        reason = 'racket_not_detected'
    return dict(handedness=label, reason=reason, agreement=agreement,
                evidence_weights_left_right=votes.tolist(), accepted_events=len(accepted),
                visual_observations_in_event_windows=visual_total,
                agreement_is_calibrated_probability=False)


def plot_metrics(path, arrays, events, decision, fps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = np.arange(len(arrays['joints_xyz_m'])) / fps
    phase = bool(arrays.get('court_aligned', False))
    fig, axes = plt.subplots(7 if phase else 5, 1, figsize=(14, 19 if phase else 14), sharex=True, constrained_layout=True)
    colors = ['tab:blue', 'tab:orange']
    for h, hand in enumerate(('Left', 'Right')):
        axes[0].plot(t, arrays['wrist_speed_torso_s'][:, h], color=colors[h], label=hand)
        axes[1].plot(t, arrays['wrists_torso'][:, h, 2], color=colors[h], label=hand)
        axes[2].scatter(t, arrays['racket_distances_player_height'][:, h], color=colors[h], s=12, label=hand)
    axes[0].set_ylabel('Wrist speed\n(torso lengths/s)')
    axes[1].set_ylabel('Wrist above shoulder\n(torso lengths)')
    axes[2].set_ylabel('Wrist to racket mask\n(player heights)')
    axes[2].axhline(THRESHOLDS['near_mask_height'], color='gray', ls='--')
    axes[2].axhline(THRESHOLDS['far_mask_height'], color='gray', ls=':')
    valid = arrays['visual_sampled']
    axes[3].scatter(t[valid], arrays['nearby_hand_count'][valid], s=12, label='Wrists near mask (not verified grips)')
    axes[3].plot(t, arrays['wrist_separation_torso'], alpha=.5, label='3D wrist separation / torso length')
    axes[3].set_ylabel('Proximity count / separation')
    for h, hand in enumerate(('Left', 'Right')):
        axes[4].plot(t, arrays['keypoints_video_pixels_confidence'][:, 9+h, 2], color=colors[h], alpha=.7, label=hand+' wrist confidence')
    axes[4].scatter(t, arrays['racket_detection_confidence'], color='green', s=12, label='Associated racket confidence')
    axes[4].axhline(.5, color='gray', ls='--')
    axes[4].set_ylabel('Model scores\n(uncalibrated)')
    if phase:
        for h, hand in enumerate(('Left', 'Right')):
            axes[5].plot(t, arrays['wrist_velocity_pelvis'][:, h, 1], color=colors[h], label=hand+' toward net')
            axes[6].plot(t, arrays['wrist_height_above_head_torso'][:, h], color=colors[h], label=hand+' above head')
        axes[5].axhline(0, color='gray', ls='--')
        axes[6].axhline(0, color='gray', ls='--')
        axes[5].set_ylabel('Toward net velocity\n(torso lengths/s)')
        axes[6].set_ylabel('Wrist above head\n(torso lengths)')
    axes[-1].set_xlabel('Motion time (s); source frame indices are saved in diagnostics.npz')
    for e in events:
        color = colors[e['final_hand']] if e['final_hand'] >= 0 else 'gray'
        for ax in axes:
            ax.axvspan(e['start']/fps, e['end']/fps, color=color, alpha=.09)
        axes[0].annotate(e['kind']+'\n'+e['evidence'], (e['peak']/fps, 0), fontsize=7, rotation=35)
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend(loc='upper right')
    fig.suptitle(f"Handedness: {decision['handedness']} — {decision['reason']}\n"
                 f"Evidence agreement {decision['agreement']:.2f} (uncalibrated); shaded areas are stroke hypotheses")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return dict(path=str(path.resolve()), size_bytes=path.stat().st_size, sha256=digest.hexdigest())


def debug_frame_status(t, arrays):
    """Explain the existing frame gates without changing any detection or vote."""
    if not arrays['visual_sampled'][t]:
        return ['Not sampled: no racket measurement on this frame']
    if arrays['racket_candidate_count'][t] == 0:
        return [f"No racket above detector score {THRESHOLDS['detector_confidence']:.2f}"]
    distances = arrays['racket_distances_player_height'][t]
    if not np.isfinite(distances).all():
        import cv2
        wrists = arrays['keypoints_video_pixels_confidence'][t, [9, 10], :2]
        box = arrays['player_box_video_pixels'][t]
        near = 0
        for i in np.flatnonzero(arrays['racket_polygon_frame'] == t):
            if arrays.get('racket_candidate_shadow_rejected', np.zeros(len(arrays['racket_polygon_frame']), bool))[i]:
                continue
            lo, hi = arrays['racket_polygon_offsets'][i:i+2]
            contour = arrays['racket_polygon_xy'][lo:hi].astype(np.float32).reshape(-1, 1, 2)
            if len(contour) >= 3:
                d = [max(0., -cv2.pointPolygonTest(contour, tuple(map(float, w)), True))/(box[3]-box[1])
                     for w in wrists]
                near += min(d) < THRESHOLDS['near_mask_height']
        if near > 1:
            return [f'{near} rackets near the tracked wrists: association ambiguous']
        return [f"No usable racket mask within {THRESHOLDS['near_mask_height']:.2f} player heights of a wrist"]
    reasons = []
    confidence = arrays['keypoints_video_pixels_confidence'][t, [9, 10], 2]
    if confidence.min() < THRESHOLDS['wrist_confidence']:
        reasons.append(f"Wrist confidence {confidence.min():.2f} < {THRESHOLDS['wrist_confidence']:.2f}")
    if arrays['nearby_hand_count'][t] == 2:
        reasons.append('Both wrists near racket: cannot choose one hand')
    other_distance = distances.max()
    if other_distance <= THRESHOLDS['far_mask_height']:
        reasons.append(f"Other wrist distance {other_distance:.2f} <= {THRESHOLDS['far_mask_height']:.2f}")
    pose = arrays['keypoints_video_pixels_confidence'][t]
    box = arrays['player_box_video_pixels'][t]
    separation = np.linalg.norm(pose[9, :2]-pose[10, :2]) / (box[3]-box[1])
    if separation <= THRESHOLDS['separated_wrists_height']:
        reasons.append(f"Wrist separation {separation:.2f} <= {THRESHOLDS['separated_wrists_height']:.2f} player heights")
    return reasons or ['Frame accepted: ' + ['left', 'right'][int(arrays['visual_hand'][t])]]


def debug_event_status(event, arrays=None):
    if event is None:
        return ['No shot window: no qualifying 3D wrist-speed peak here']
    if event['evidence'] == 'conflict':
        return ['Rejected: visible racket hand conflicts with strong serve motion']
    if event['final_hand'] >= 0:
        return ['Shot vote: ' + ['left', 'right'][event['final_hand']] + ' / ' + event['evidence']]
    if event.get('phase_geometry'):
        reasons = []
        for h, hand in enumerate(('L', 'R')):
            reasons.extend(hand+': '+reason for reason in event['geometry_rejections'][h])
        if event.get('visual_hand', -1) >= 0 and not event.get('visual_is_stroke'):
            reasons.append('Visible racket holding has no supported swing phase')
        if max(event['visual_sample_counts']) < THRESHOLDS['min_visual_samples']:
            reasons.append('Too few accepted visual frames (need 3 for winner)')
        return reasons or ['No decisive stroke evidence']
    reasons = []
    if event['hand'] < 0:
        winner = int(np.argmax(event['geometry_scores']))
        for value, minimum, label in [(event['geometry_scores'][winner], THRESHOLDS['min_geometry_score'], '3D arm score'),
                                      (event['excursion'][winner], THRESHOLDS['min_excursion_torso'], '3D arm travel'),
                                      (event['score_ratio'], THRESHOLDS['min_arm_score_ratio'], '3D arm-score ratio')]:
            if value < minimum:
                reasons.append(f'{label} {value:.2f} < {minimum:.2f}')
        if arrays is not None:
            speed = arrays['wrist_speed_torso_s'][event['start']:event['end']].max()
            if speed >= THRESHOLDS['max_wrist_speed_torso_s']:
                reasons.append(f"3D wrist speed {speed:.2f} >= {THRESHOLDS['max_wrist_speed_torso_s']:.2f}")
    if max(event['visual_sample_counts']) < THRESHOLDS['min_visual_samples']:
        reasons.append(f"Too few accepted visual frames: L/R={event['visual_sample_counts']} (need 3 for winner)")
    if event['visual_agreement'] < THRESHOLDS['visual_agreement']:
        reasons.append(f"Visual agreement {event['visual_agreement']:.2f} < {THRESHOLDS['visual_agreement']:.2f}")
    if event['kind'] != 'serve_like':
        reasons.append('Groundstroke motion alone cannot decide the racket hand')
    else:
        if event['score_ratio'] < THRESHOLDS['strong_serve_score_ratio']:
            reasons.append(f"Serve arm-score ratio {event['score_ratio']:.2f} < {THRESHOLDS['strong_serve_score_ratio']:.2f}")
        if event['wrist_reliable_fraction'] < THRESHOLDS['min_reliable_wrist_fraction']:
            reasons.append(f"Reliable-wrist fraction {event['wrist_reliable_fraction']:.2f} < {THRESHOLDS['min_reliable_wrist_fraction']:.2f}")
    return reasons


def debug_overlay_lines(t, source_frame, event, decision, arrays):
    """A short human summary; numerical diagnostics stay in NPZ and metrics.png."""
    names = ('left', 'right')
    final = decision['handedness']
    if final == 'unknown':
        reason = {'conflicting_evidence': 'conflicting strokes',
                  'insufficient_stroke_evidence': 'not enough clear strokes',
                  'racket_not_detected': 'racket not found'}.get(decision['reason'], 'unclear')
        final += ' - '+reason
    lines = ['Final hand: '+final, f'Frame: {t} | source: {source_frame}']
    if event is None:
        lines.append('Stroke: none detected')
    else:
        kind = 'overhead candidate' if event['kind'] == 'serve_like' else 'groundstroke candidate'
        hand = event['final_hand']
        if hand >= 0:
            evidence = 'video + motion' if event['evidence'] == 'visual_and_geometry' else (
                'motion only' if event['evidence'] in ('serve_geometry', 'stroke_geometry') else 'video')
            lines.append(f'Stroke: {kind}, {names[hand]} ({evidence})')
        else:
            lines.append('Stroke: '+kind+' - no vote')
    if not arrays['visual_sampled'][t]:
        racket = 'not checked on this frame'
    elif arrays['racket_candidate_count'][t] == 0:
        racket = 'not found'
    elif arrays['visual_hand'][t] >= 0:
        racket = names[int(arrays['visual_hand'][t])]+' wrist nearby'
    elif arrays['nearby_hand_count'][t] == 2:
        racket = 'both wrists nearby'
    else:
        racket = 'hand unclear'
    lines.append('Racket: '+racket)
    if event is not None and event['final_hand'] < 0:
        rejected = event.get('geometry_rejections', [])
        if event['evidence'] == 'conflict':
            reason = 'Video and motion disagree'
        elif event.get('visual_hand', -1) >= 0 and not event.get('visual_is_stroke', True):
            reason = 'Holding the racket, no clear swing'
        elif rejected and all(any('wrists together' in r for r in arm) for arm in rejected):
            reason = 'No clear one-handed swing'
        elif rejected and all('weak forward swing' in arm for arm in rejected):
            reason = 'No strong forward swing'
        else:
            reason = 'Not enough clear stroke evidence'
        lines.append('Why no vote: '+reason)
    return lines


def render_debug_video(path, arrays, events, decision, video_path, fps):
    """Second decoding pass only in verbose mode; no model calls or array edits."""
    import cv2
    import imageio.v2 as imageio
    import textwrap
    frames = arrays['video_frame']
    capture = cv2.VideoCapture(str(video_path))
    writer = None
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open debug video source: {video_path}')
        source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = min(1., 960/source_width)
        width = max(2, int(source_width*scale)//2*2)
        height = max(2, int(source_height*scale)//2*2)
        xy_scale = np.array([width/source_width, height/source_height])
        writer = imageio.get_writer(str(path), fps=fps, codec='libx264',
                                    pixelformat='yuv420p', macro_block_size=2,
                                    ffmpeg_params=['-preset', 'veryfast', '-crf', '26',
                                                   '-movflags', '+faststart'])
        event_at = np.full(len(frames), -1, dtype=int)
        for i, event in enumerate(events):
            event_at[event['start']:event['end']] = i
        polygons_at = {}
        for i, t in enumerate(arrays['racket_polygon_frame']):
            polygons_at.setdefault(int(t), []).append(i)
        t = 0
        for source_frame in range(int(frames[-1])+1):
            ok, original = capture.read()
            if not ok:
                raise ValueError(f'Video ended before debug frame {source_frame}')
            if source_frame < frames[0]:
                continue
            if source_frame != frames[t]:
                raise ValueError('Debug frame mapping must be contiguous')
            image = cv2.resize(original, (width, height))
            pose = arrays['keypoints_video_pixels_confidence'][t]
            for joint, color, hand in [(9, (255, 180, 50), 'L'), (10, (30, 160, 255), 'R')]:
                point = np.rint(pose[joint, :2]*xy_scale).astype(np.int32)
                cv2.circle(image, tuple(point), 3, color, -1)
                cv2.putText(image, hand, tuple(point+[5, -5]),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
            for i in polygons_at.get(t, []):
                lo, hi = arrays['racket_polygon_offsets'][i:i+2]
                polygon = np.rint(arrays['racket_polygon_xy'][lo:hi]*xy_scale).astype(np.int32)
                if len(polygon) < 3:
                    continue
                shadow = arrays.get('racket_candidate_shadow_rejected', np.zeros(len(arrays['racket_polygon_frame']), bool))[i]
                color = (120, 120, 120) if shadow else (0, 255, 255)
                cv2.polylines(image, [polygon], True, color, 1 if shadow else 2)
            event = events[event_at[t]] if event_at[t] >= 0 else None
            lines = debug_overlay_lines(t, source_frame, event, decision, arrays)
            panel_width = min(width, 450)
            wrapped = [part for line in lines for part in textwrap.wrap(line, max(12, (panel_width-16)//7))]
            panel_height = min(height, 18*len(wrapped)+12)
            cv2.rectangle(image, (0, 0), (panel_width, panel_height), (0, 0, 0), -1)
            for row, line in enumerate(wrapped):
                if 20+row*18 >= height:
                    break
                cv2.putText(image, line, (8, 17+row*18), cv2.FONT_HERSHEY_SIMPLEX,
                            .43, (255, 255, 255), 1, cv2.LINE_AA)
            writer.append_data(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            t += 1
    finally:
        capture.release()
        if writer is not None:
            writer.close()
    return dict(file=path.name, frame_count=int(len(frames)), fps=fps, width=width, height=height,
                codec='h264', pixel_format='yuv420p')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True, help='One grounded MotionLib folder (not an MP4)')
    parser.add_argument('--tp_dir', type=Path, required=True, help='TennisProject CSV directory (e.g. TennisProject/res_2)')
    parser.add_argument('--higher_res_dir', type=Path, required=True, help='Original full-resolution video directory (e.g. TennisProject/chopped_2)')
    parser.add_argument('--gvhmr_dir', type=Path, required=True, help='GVHMR output root or matching clip folder')
    parser.add_argument('--out-dir', type=Path, help='Default: <video>/handedness/')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_MODEL, help='Pretrained YOLO COCO segmentation weights')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--sample-stride', type=int, default=3, help='Visual frame stride (default: 10 FPS at 30 FPS input)')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--verbose', action='store_true', help='Save debug.mp4 with detection and decision overlays; no extra model inference')
    args = parser.parse_args(argv)
    if args.sample_stride < 1 or args.imgsz < 32 or args.cpu_threads < 1:
        parser.error('sample stride, image size and thread count must be positive')
    if not args.checkpoint.is_file():
        parser.error(f'Missing pretrained segmentation checkpoint: {args.checkpoint}. '
                     'Download yolov8x-seg.pt from the Ultralytics assets release; no training is needed.')
    positions, fps, sequence, motion_path = load_motion(args.video)
    inputs = resolve_inputs(args, len(positions), fps, sequence)
    arrays = motion_features(positions, fps, court_aligned=inputs['court_aligned'])
    events = stroke_events(arrays, fps)
    print(f'{sequence}: {len(positions)} frames; {len(events)} stroke hypotheses; decoding only {inputs["video_path"]}', flush=True)
    visual, model_info = visual_evidence(inputs, events, args)
    arrays.update(visual)
    decision = decide(events, arrays, inputs['pose'], fps)
    arrays.update(video_frame=inputs['video_frames'], tp_csv_local_frame=inputs['csv_local_frames'],
                  source_frame=np.arange(inputs['source']['start_frame'], inputs['source']['end_frame']),
                  time_seconds=np.arange(len(positions))/fps, player_box_video_pixels=inputs['boxes'],
                  keypoints_video_pixels_confidence=inputs['pose'], ball_csv_pixels=inputs['ball_csv_pixels'])
    for field in ('start', 'end', 'peak', 'hand', 'final_hand', 'score_ratio', 'vote_weight',
                  'geometry_scores', 'visual_sample_counts', 'visual_agreement',
                  'excursion', 'overhead_height', 'downward_excursion',
                  'separated_fraction', 'wrist_reliable_fraction', 'kind', 'evidence',
                  'geometry_corroborates_visual'):
        arrays['event_'+field] = np.asarray([e[field] for e in events])
    if inputs['court_aligned']:
        for field in ('stroke_support', 'overhead_hands', 'toss_support', 'attack_frames', 'strong_overhead', 'strong_groundstroke', 'visual_is_stroke'):
            arrays['event_'+field] = np.asarray([e[field] for e in events])
        for metric in ('forward_speed', 'other_forward_speed', 'elbow_extension', 'reach_change',
                       'horizontal_excursion', 'separation_shoulders', 'velocity_cosine', 'above_head', 'overhead_drop', 'forward_support_frames',
                       'elbow_change_at_attack', 'elbow_recovery_degrees', 'extension_start_frame', 'extension_peak_frame', 'reach_peak_frame'):
            arrays['event_phase_'+metric] = np.asarray([[m[metric] for m in e['phase_metrics']] for e in events])
    out = args.out_dir or args.video / 'handedness'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'diagnostics.npz', **arrays)
    plot_metrics(out / 'metrics.png', arrays, events, decision, fps)
    report = dict(schema_version=2, sequence=sequence, **decision, fps=fps,
                  label_semantics='Anatomical racket hand in reconstructed motion; not coordinate-system handedness',
                  method='Frozen YOLO instance segmentation + cached ViTPose + rule-based 3D stroke scoring; no training',
                  source=inputs['source'], high_res_video=str(inputs['video_path'].resolve()),
                  pose_to_video_scale=inputs['pose_to_video_scale'].tolist(), thresholds=THRESHOLDS,
                  geometry_coordinates='pelvis-relative court axes + shoulder-relative torso axes' if inputs['court_aligned'] else 'legacy shoulder-relative torso axes (court alignment unavailable)',
                  events=events, models=model_info,
                  arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  summary={'sampled_frames': int(arrays['visual_sampled'].sum()),
                           'frames_with_racket_candidates': int((arrays['racket_candidate_count'] > 0).sum()),
                           'accepted_visual_frames': int((arrays['visual_hand'] >= 0).sum())},
                  inputs={name: fingerprint(path) for name, path in
                          [('motion', motion_path), ('tp_csv', inputs['csv_path']),
                           ('high_res_video', inputs['video_path']), ('raw_pose', inputs['pose_path']),
                           ('checkpoint', args.checkpoint),
                           ('source_metadata', inputs['gvhmr_directory'] / '0_input_video.json'),
                           ('correction_metadata', args.video / 'args.yml'),
                           ('script', Path(__file__))]},
                  diagnostics='diagnostics.npz', metrics='metrics.png',
                  definitions=dict(hand_index='0=left, 1=right, -1=unknown',
                                   event_ranges='Motion frames [start, end); event kinds are heuristic hypotheses',
                                   nearby_hand_count='-1=unavailable/ambiguous; otherwise wrist proximity, not confirmed grip count',
                                   racket_polygons='High-resolution source pixel coordinates; offsets delimit each detection; frame indexes motion frames',
                                   ball_csv_pixels='Unmodified TP CSV coordinates; not used for decisions',
                                   missing='NaN or -1; unsampled visual frames are never interpolated'))
    if args.verbose:
        report['debug_video'] = render_debug_video(out / 'debug.mp4', arrays, events,
                                                  decision, inputs['video_path'], fps)
    (out / 'handedness.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(decision, indent=2), flush=True)
    print(f'Artifacts: {out.resolve()}', flush=True)
    return report


if __name__ == '__main__':
    main()
