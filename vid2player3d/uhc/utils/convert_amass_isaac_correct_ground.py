"""Ground correction helpers and AMASS-to-Isaac motion library conversion.

Importing this module does not parse arguments, load motion data, or initialize
SMPL/MuJoCo. Simulation dependencies are loaded only when converting a sequence.
"""

import argparse
import ast
import json
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .ground_drift import (detect_support, fit_vertical_drift, foot_vertex_indices,
                               get_foot_vertices)
else:
    from ground_drift import (detect_support, fit_vertical_drift, foot_vertex_indices,
                              get_foot_vertices)
from tqdm import tqdm

# TennisProject/court_reference.py and main.py. These are reference-image
# pixels, not input-video pixels. Match the downstream renderer baselines at
# +/-11.89 m and the controller's near-player side at negative Y.
TP_IMAGE_SIZE = (640, 360)
COURT_WIDTH = 10.97
COURT_LENGTH = 23.78
TP_NET_CENTER = np.array([832.5, 1748.0])
TP_METERS_PER_PIXEL = np.array([COURT_WIDTH / 1093, -COURT_LENGTH / 2374])
TP_COURT_POINTS = np.array([
    (286, 561), (1379, 561), (286, 2935), (1379, 2935),
    (423, 561), (423, 2935), (1242, 561), (1242, 2935),
    (423, 1110), (1242, 1110), (423, 2386), (1242, 2386),
    (832, 1110), (832, 2386),
], dtype=np.float64)
HIP_INDICES = (11, 12)  # GVHMR/hmr4d/configs/demo.yaml: COCO17.
HIP_CONFIDENCE_THRESHOLD = 0.4
MAX_COURT_REPROJECTION_PX = 8.0  # At 640x360, after court focal calibration.
MAX_COURT_KEYPOINT_ERROR_PX = 2.0
COURT_FOCAL_SCALE_BOUNDS = (.1, 10.)


def add_input_arguments(parser):
    parser.add_argument('--gvhmr_dir', type=Path, required=True,
                        help='One GVHMR output folder containing AMASS, video, JSON and preprocess/')
    parser.add_argument('--tennisproject_data', '--csv', dest='tennisproject_data',
                        type=Path, required=True, help='Matching TennisProject CSV')
    parser.add_argument('--disable_xy_correction', action='store_true')
    parser.add_argument('--disable-ik-correction', '--disable_ik_correction',
                        dest='disable_ik_correction', action='store_true',
                        help='Disable contact-anchor leg IK (enabled by default); retain the same root trajectory')


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Convert AMASS motions with ground correction")
    add_input_arguments(parser)
    parser.add_argument('--out_dir', type=str, default="data/motion_lib/amass")
    parser.add_argument('--num_seq', type=int, default=None)
    parser.add_argument('--num_motion_libs', type=int, default=1)
    parser.add_argument('--no_show', action='store_true', help='Save plots without opening windows')
    parser.add_argument('--verbose', action='store_true',
                        help='Save CUDA-rendered full-court ghost and close pre/post-IK MP4s; suppress plot windows')
    return parser


def normalized_video_name(value):
    name = Path(str(value)).name
    if name.endswith(('.mp4', '.csv', '.pkl')):
        name = name.rsplit('.', 1)[0]
    return name[2:] if name.startswith('0-') else name


def court_points_meters():
    return np.column_stack(((TP_COURT_POINTS - TP_NET_CENTER) * TP_METERS_PER_PIXEL,
                            np.zeros(len(TP_COURT_POINTS))))


def _court_camera_correspondences(inv_matrix, intrinsic, court_kps):
    """Validate coordinates and recover subpixel court image correspondences."""
    import cv2

    h = np.asarray(inv_matrix, dtype=np.float64)
    k = np.asarray(intrinsic, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all() or np.linalg.matrix_rank(h) != 3:
        raise ValueError('Missing or singular image-to-court homography')
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError('Invalid camera intrinsics')
    if (not np.allclose(k[2], [0, 0, 1])
            or abs(k[0, 1]) > 1e-8 or abs(k[1, 0]) > 1e-8):
        raise ValueError('Expected zero-skew pinhole intrinsics')
    image_points = cv2.perspectiveTransform(TP_COURT_POINTS[:, None], np.linalg.inv(h))[:, 0]
    if not np.isfinite(image_points).all():
        raise ValueError('Homography projects court points to infinity')
    if court_kps is not None:
        if court_kps.shape != (14, 2) or not np.isfinite(court_kps).all():
            raise ValueError('Expected 14 finite court keypoints')
        disagreement = np.linalg.norm(court_kps - image_points, axis=1).max()
        if disagreement > MAX_COURT_KEYPOINT_ERROR_PX:
            raise ValueError(f'Court keypoints/homography disagree by {disagreement:.2f}px; check resolution/source')
    return court_points_meters(), image_points


def _fit_court_extrinsics(world_points, image_points, intrinsic):
    import cv2

    k = intrinsic
    ok, rvec, tvec = cv2.solvePnP(world_points, image_points, k, None,
                                 flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError('Court camera pose estimation failed')
    rotation = cv2.Rodrigues(rvec)[0]
    translation = tvec[:, 0]
    center = -rotation.T @ translation
    depth = (world_points @ rotation.T + translation)[:, 2]
    projected = cv2.projectPoints(world_points, rvec, tvec, k, None)[0][:, 0]
    rms = float(np.sqrt(np.mean(np.sum((projected - image_points) ** 2, axis=1))))
    if not np.isfinite(rms) or center[2] <= 0 or np.any(depth <= 0):
        raise ValueError(f'Invalid court camera fit (RMS={rms:.2f}px, camera height={center[2]:.2f}m)')
    return rotation, translation, rms


def _check_court_reprojection(rotation, translation, rms):
    if rms > MAX_COURT_REPROJECTION_PX:
        center = -rotation.T @ translation
        raise ValueError(f'Invalid court camera fit (RMS={rms:.2f}px, camera height={center[2]:.2f}m)')


def estimate_court_camera(inv_matrix, intrinsic, court_kps=None):
    """Fit extrinsics with a fixed K; coordinates are 640x360 pixels.

    Use calibrate_court_camera for GVHMR inputs: their K is an assumed model
    input (normally image-diagonal focal length), not recovered video calibration.
    """
    world, pixels = _court_camera_correspondences(inv_matrix, intrinsic, court_kps)
    rotation, translation, rms = _fit_court_extrinsics(world, pixels, np.asarray(intrinsic))
    _check_court_reprojection(rotation, translation, rms)
    return rotation, translation, rms


def calibrate_court_camera(inv_matrix, intrinsic_prior, court_kps=None):
    """Refine focal length from the metric court, then fit court->camera pose.

    K_fullimg is the intrinsics assumption supplied to GVHMR. Its principal point
    and fx/fy ratio are retained, while one common focal multiplier is fitted to
    court reprojection. Use the returned K for hip rays as well as extrinsics.
    There is no residual-threshold relaxation or unchecked fallback. In the
    frontoparallel limit a plane cannot identify focal length: explicitly retain
    the prior and mark it unobservable, subject to the same validation.
    """
    import cv2
    from scipy.optimize import minimize_scalar

    prior = np.asarray(intrinsic_prior, dtype=np.float64)
    world, pixels = _court_camera_correspondences(inv_matrix, prior, court_kps)
    # Metric court XY -> reference pixels -> image pixels. A frontoparallel
    # plane has no perspective terms, so focal and distance cannot be separated.
    metric_to_reference = np.array([
        [1/TP_METERS_PER_PIXEL[0], 0, TP_NET_CENTER[0]],
        [0, 1/TP_METERS_PER_PIXEL[1], TP_NET_CENTER[1]],
        [0, 0, 1.]])
    metric_h = np.linalg.solve(np.asarray(inv_matrix, dtype=float), metric_to_reference)
    normalized_h = np.linalg.solve(prior, metric_h)
    perspective = float(np.sum(normalized_h[2, :2]**2) / np.sum(normalized_h[:, :2]**2))
    observable = perspective > 1e-8

    def fit(log_scale):
        calibrated = prior.copy()
        calibrated[[0, 1], [0, 1]] *= np.exp(log_scale)
        rotation, translation, rms = _fit_court_extrinsics(world, pixels, calibrated)
        return rotation, translation, calibrated, rms

    try:
        prior_rms = fit(0.)[3]
    except (ValueError, cv2.error):
        prior_rms = None

    log_scale = 0.
    if observable:
        def objective(value):
            try:
                return fit(value)[3]**2
            except (ValueError, cv2.error):
                return 1e12

        bounds = np.log(COURT_FOCAL_SCALE_BOUNDS)
        # Coarse bracketing avoids trusting a single local PnP minimum over a
        # wide focal range. All candidates must put the court in front of an
        # above-ground camera.
        grid = np.unique(np.r_[np.linspace(*bounds, 17), 0.])
        scores = np.array([objective(value) for value in grid])
        best = int(np.argmin(scores))
        if best == 0 or best == len(grid)-1 or scores[best] >= 1e12:
            raise ValueError('Court focal calibration has no physical interior solution within focal bounds')
        result = minimize_scalar(objective, bounds=(grid[best-1], grid[best+1]),
                                 method='bounded', options={'xatol': 1e-9})
        if not result.success:
            raise ValueError('Court focal calibration did not converge')
        log_scale = float(result.x)
    rotation, translation, calibrated, rms = fit(log_scale)
    _check_court_reprojection(rotation, translation, rms)
    return rotation, translation, calibrated, rms, {
        'focal_scale': float(np.exp(log_scale)), 'focal_observable': observable,
        'gvhmr_prior_reprojection_rms_px': prior_rms,
    }


def intersect_rays_at_height(image_points, intrinsic, rotation, translation, heights):
    """Intersect each camera ray with its known court Z plane (all batched)."""
    pixels = np.column_stack((image_points, np.ones(len(image_points))))
    rays_camera = np.linalg.solve(intrinsic, pixels[..., None])[..., 0]
    camera_to_court = rotation.transpose(0, 2, 1)
    rays = np.einsum('nij,nj->ni', camera_to_court, rays_camera)
    centers = -np.einsum('nij,nj->ni', camera_to_court, translation)
    if np.any(np.abs(rays[:, 2]) < 1e-6):
        raise ValueError('Hip ray is parallel to the requested height plane')
    distance = (heights - centers[:, 2]) / rays[:, 2]
    if not np.isfinite(distance).all() or np.any(distance <= 0):
        raise ValueError('Hip height intersects the viewing ray behind the camera')
    return centers + distance[:, None] * rays


def court_heading_rotations(camera_rotation, incam_root_rotation, amass_root_rotation):
    """Project the inferred world->court rotation onto SO(2), preserving Z.

    Camera/world SMPL root rotations describe the same body. Their relative
    rotation supplies world->camera; court extrinsics complete the transform.
    Only yaw is applied, keeping the existing gravity and height estimates.
    """
    from scipy.spatial.transform import Rotation

    relative = camera_rotation.transpose(0, 2, 1) @ incam_root_rotation @ amass_root_rotation.transpose(0, 2, 1)
    sine = relative[:, 1, 0] - relative[:, 0, 1]
    cosine = relative[:, 0, 0] + relative[:, 1, 1]
    if np.any(np.hypot(sine, cosine) < 1e-6):
        raise ValueError('Cannot determine court yaw from the camera/body rotations')
    yaw = np.arctan2(sine, cosine)
    rotations = Rotation.from_euler('z', yaw).as_matrix()
    residual = Rotation.from_matrix(rotations.transpose(0, 2, 1) @ relative).magnitude()
    return rotations, yaw, residual


def load_correction_inputs(gvhmr_dir, csv_path, disable_xy=False, disable_ik=False):
    """Load one clip, validate artifact identity, and join exact source frames.

    Missing/ambiguous frames and unusable calibration fail explicitly instead
    of freezing the player or silently applying a different clip's trajectory.
    """
    import cv2
    import torch
    from scipy.spatial.transform import Rotation

    directory, csv_path = Path(gvhmr_dir).resolve(), Path(csv_path).resolve()
    amass_paths = sorted(directory.glob('*_amass.pkl'))
    if len(amass_paths) != 1:
        raise ValueError(f'Expected exactly one *_amass.pkl in {directory}, found {len(amass_paths)}')
    data = joblib.load(amass_paths[0])
    if len(data) != 1:
        raise ValueError('A GVHMR clip folder must contain exactly one AMASS sequence')
    sequence_name, entry = next(iter(data.items()))
    metadata = json.loads((directory / '0_input_video.json').read_text())
    source = metadata['source']
    start, end = int(source['start_frame']), int(source['end_frame'])
    count = len(entry['pose_aa'])
    if count < 2 or end - start != count or len(entry['trans_orig']) != count:
        raise ValueError('JSON frame range and AMASS lengths disagree (or fewer than two frames)')
    fps = float(source['fps'])
    if not np.isclose(fps, 30) or not np.isclose(float(entry.get('fps', fps)), fps):
        raise ValueError('Expected matching 30 FPS GVHMR source and AMASS data')
    video = cv2.VideoCapture(str(directory / '0_input_video.mp4'))
    try:
        width, height = video.get(cv2.CAP_PROP_FRAME_WIDTH), video.get(cv2.CAP_PROP_FRAME_HEIGHT)
        video_count, video_fps = video.get(cv2.CAP_PROP_FRAME_COUNT), video.get(cv2.CAP_PROP_FPS)
    finally:
        video.release()
    if width <= 0 or height <= 0 or int(video_count) != count or not np.isclose(video_fps, fps):
        raise ValueError('Input video dimensions/frame count/FPS disagree with metadata')
    context = {'enabled': not disable_xy}
    result_path = directory / 'hmr4d_results.pt'
    results = torch.load(str(result_path), map_location='cpu') if result_path.exists() else {}
    logits = results.get('net_outputs', {}).get('static_conf_logits')
    if logits is not None:
        if tuple(logits.shape) != (1, count, 6) or not torch.isfinite(logits).all():
            raise ValueError('GVHMR stationary logits must be finite with shape (1, frames, 6)')
        context['stationary_probability'] = logits[0, :, :4].sigmoid().numpy()
    else:
        raise ValueError('Vertical drift correction requires net_outputs/static_conf_logits '
                         'in hmr4d_results.pt; regenerate GVHMR results')
    provenance = {
        'gvhmr_dir': str(directory), 'tennisproject_data': str(csv_path),
        'amass_data': str(amass_paths[0]), 'source': source,
        'sequence_name': str(sequence_name), 'frame_count': count, 'fps': fps,
        'frame_join': 'CSV global_frame = source.start_frame + motion frame; end_frame is exclusive; no skipped frames',
        'input_video_size': [int(width), int(height)],
        'xy_enabled': not disable_xy,
        'ground_correction_version': 2,
        'coordinate_system': {'units': 'meters', 'origin': 'net center on ground',
                              'x': 'reference court right', 'y': 'toward far baseline', 'z': 'up',
                              'near_baseline_y': -COURT_LENGTH / 2,
                              'quaternion_order': 'xyzw', 'handedness': 'right'},
        'constants': {'tp_image_size': list(TP_IMAGE_SIZE), 'tp_net_center': TP_NET_CENTER.tolist(),
                      'tp_meters_per_pixel': TP_METERS_PER_PIXEL.tolist(),
                      'hip_indices': list(HIP_INDICES), 'hip_confidence_threshold': HIP_CONFIDENCE_THRESHOLD,
                      'max_camera_reprojection_px': MAX_COURT_REPROJECTION_PX,
                      'max_court_keypoint_error_px': MAX_COURT_KEYPOINT_ERROR_PX},
        'xy_temporal_smoothing': False,
        'ik_enabled': not disable_ik,
        'z_correction': 'geometry-supported vertical drift with pelvis/sole flight checks; stationary foot locks separate, before court alignment',
        'downstream_height_adjustment': 'Explicit floor Z=0; min_verts_h=0 prevents mean-airborne-height subtraction',
    }
    # Grounding always uses stationary predictions, including with XY and IK
    # disabled. Verify that they belong to the exported motion in every mode.
    global_params = results['smpl_params_global']
    global_orient = global_params['global_orient'].numpy()
    if (global_orient.shape != (count, 3)
            or tuple(global_params['transl'].shape) != (count, 3)
            or tuple(global_params['body_pose'].shape) != (count, 63)):
        raise ValueError('GVHMR global motion and AMASS frame counts/shapes disagree')
    export_rotation = Rotation.from_euler('x', np.pi / 2).as_matrix()
    amass_rotation = Rotation.from_rotvec(entry['pose_aa'][:, :3]).as_matrix()
    expected_rotation = export_rotation @ Rotation.from_rotvec(global_orient).as_matrix()
    expected_trans = global_params['transl'].numpy() @ export_rotation.T
    expected_trans[:, 2] -= expected_trans[0, 2] - 0.92
    if (not np.allclose(amass_rotation, expected_rotation, atol=1e-5)
            or not np.allclose(entry['pose_aa'][:, 3:66], global_params['body_pose'].numpy(), atol=1e-5)
            or not np.allclose(entry['trans_orig'], expected_trans, atol=1e-5)
            or not np.allclose(entry['beta'][:10], global_params['betas'][0].numpy()[:10], atol=1e-5)):
        raise ValueError('AMASS and hmr4d_results do not describe the same exported motion')
    if disable_xy:
        provenance['coordinate_system'] = {'units': 'meters', 'z': 'up', 'xy': 'original GVHMR frame'}
        return data, context, provenance
    name = normalized_video_name(source['path'])
    if normalized_video_name(amass_paths[0].stem[:-6]) != name:
        raise ValueError('AMASS filename and JSON source video disagree')
    df = pd.read_csv(csv_path)
    if 'output_video_name' in df:
        df = df[df.output_video_name.map(normalized_video_name) == name]
    elif normalized_video_name(csv_path) != name:
        raise ValueError('CSV filename does not match the source video')
    if 'global_frame' not in df or 'inv_matrix' not in df or 'court_kps' not in df:
        raise ValueError('CSV requires global_frame, inv_matrix and court_kps columns')
    source_frames = np.arange(start, end)
    selected = df[df.global_frame.isin(source_frames)]
    if selected.global_frame.duplicated().any() or len(selected) != count:
        raise ValueError('CSV must contain exactly one row for each source frame in the clip')
    selected = selected.set_index('global_frame').loc[source_frames]
    poses = torch.load(str(directory / 'preprocess/vitpose.pt'), map_location='cpu').numpy()
    k = results['K_fullimg'].numpy().astype(np.float64)
    incam = results['smpl_params_incam']['global_orient'].numpy()
    if poses.shape != (count, 17, 3) or k.shape != (count, 3, 3) or incam.shape != (count, 3) or global_orient.shape != (count, 3):
        raise ValueError('ViTPose, camera and AMASS frame counts/shapes disagree')
    hips = poses[:, HIP_INDICES, :]
    valid = np.isfinite(hips).all(axis=(1, 2)) & (hips[:, :, 2] > HIP_CONFIDENCE_THRESHOLD).all(axis=1)
    if not valid.all():
        raise ValueError(f'Unusable processed hip detections at motion frames {np.flatnonzero(~valid)[:10].tolist()}')
    scale = np.array(TP_IMAGE_SIZE) / [width, height]
    k[:, :2, :] *= scale[None, :, None]
    prior_k = k.copy()
    rotations, translations, errors, calibrated_k, focal_diagnostics = [], [], [], [], []
    for frame, row in selected.iterrows():
        try:
            # NumPy's CSV matrix string has whitespace/newlines, not commas.
            values = np.fromstring(str(row.inv_matrix).replace('[', ' ').replace(']', ' '), sep=' ')
            h = values.reshape(3, 3)
            court_kps = np.asarray(ast.literal_eval(row.court_kps), dtype=np.float64) * scale
            rotation, translation, frame_k, error, focal_info = calibrate_court_camera(
                h, prior_k[len(rotations)], court_kps)
        except (ValueError, SyntaxError, TypeError) as exc:
            raise ValueError(f'CSV global_frame {frame}: {exc}') from exc
        rotations.append(rotation)
        translations.append(translation)
        errors.append(error)
        calibrated_k.append(frame_k)
        focal_diagnostics.append(focal_info)
    k = np.stack(calibrated_k)
    rotations, translations = np.stack(rotations), np.stack(translations)
    yaw_rotation, yaw, residual = court_heading_rotations(
        rotations, Rotation.from_rotvec(incam).as_matrix(), amass_rotation)
    context.update(intrinsic=k, camera_rotation=rotations, camera_translation=translations,
                   hip_pixels=hips[:, :, :2].mean(axis=1) * scale, yaw_rotation=yaw_rotation)
    provenance['camera'] = {
        'method': 'court-derived focal refinement + solvePnP; zero distortion assumed',
        'intrinsics_source': 'metric court homography; GVHMR K_fullimg supplies principal point and fx/fy ratio',
        'gvhmr_intrinsics_note': 'K_fullimg is a supplied model input, normally image-diagonal focal length; not measured calibration',
        'focal_scale_search_bounds': list(COURT_FOCAL_SCALE_BOUNDS),
        'unobservable_focal_policy': 'retain GVHMR prior for frontoparallel court; still enforce physical and reprojection checks',
        'rotation_convention': 'p_camera = R_court_to_camera @ p_court + t_court_to_camera',
        'intrinsics_640x360': k,
        'gvhmr_intrinsics_640x360': prior_k,
        'focal_scale_from_gvhmr': np.array([item['focal_scale'] for item in focal_diagnostics]),
        'focal_observable': np.array([item['focal_observable'] for item in focal_diagnostics]),
        'gvhmr_prior_reprojection_rms_640x360_px': np.array([
            np.nan if item['gvhmr_prior_reprojection_rms_px'] is None
            else item['gvhmr_prior_reprojection_rms_px'] for item in focal_diagnostics]),
        'court_to_camera_rotation': rotations, 'court_to_camera_translation': translations,
        'reprojection_rms_640x360_px': np.asarray(errors),
        'reprojection_rms_median_px': float(np.median(errors)),
        'reprojection_rms_max_px': float(np.max(errors)),
        'world_to_court_yaw_radians': yaw,
        'discarded_tilt_radians': residual,
        'hip_confidence_note': 'Processed ViTPose scores include validity=1 for upstream interpolated joints',
    }
    print(f'Court calibration: median/max RMS {np.median(errors):.2f}/{max(errors):.2f}px at 640x360')
    print(f"Court focal scale relative to GVHMR input: median {np.median(provenance['camera']['focal_scale_from_gvhmr']):.3f}")
    return data, context, provenance


def apply_camera_xy(root_trans, grounded_root, joints, pose_aa, context):
    """Recover root XY from hip rays and pose-dependent hip/root offsets."""
    from scipy.spatial.transform import Rotation

    yaw = context['yaw_rotation']
    # SMPL rotates about its true rest pelvis; XML rounds that pivot slightly.
    hip_relative = np.einsum('nij,nj->ni', yaw, joints[:, [1, 2]].mean(axis=1) - joints[:, 0])
    hip_relative += joints[:, 0] - root_trans
    hip_height = grounded_root[:, 2] + hip_relative[:, 2]
    hip_world = intersect_rays_at_height(context['hip_pixels'], context['intrinsic'],
                                        context['camera_rotation'], context['camera_translation'], hip_height)
    corrected_root = grounded_root.copy()
    corrected_root[:, :2] = hip_world[:, :2] - hip_relative[:, :2]
    corrected_pose = pose_aa.copy()
    corrected_pose[:, :3] = Rotation.from_matrix(
        yaw @ Rotation.from_rotvec(pose_aa[:, :3]).as_matrix()).as_rotvec()
    # A fixed first-frame registration lets plots compare trajectory changes
    # without confusing a different world origin/heading with drift correction.
    reference_root = (root_trans - root_trans[0]) @ yaw[0].T
    reference_root[:, :2] += corrected_root[0, :2]
    reference_root[:, 2] = root_trans[:, 2]
    return corrected_root, corrected_pose, reference_root, hip_world


def save_correction_metadata(out_dir, args, provenance, sequences):
    """Write a short YAML summary and lossless per-frame NumPy diagnostics.

    The pickle mirrors the camera/sequences sections of the YAML. Array row i
    corresponds to source.start_frame + i; source.end_frame is exclusive.
    Copies keep repeated saves (including video metadata updates) non-mutating.
    """
    import yaml

    metadata = dict(provenance)
    metadata['arguments'] = {key: str(value) if isinstance(value, Path) else value
                             for key, value in vars(args).items()}
    diagnostics = {'camera': {}, 'sequences': {}}
    if 'camera' in metadata:
        camera = metadata['camera'] = dict(metadata['camera'])
        for key in ('intrinsics_640x360', 'gvhmr_intrinsics_640x360',
                    'focal_scale_from_gvhmr', 'focal_observable',
                    'gvhmr_prior_reprojection_rms_640x360_px', 'court_to_camera_rotation',
                    'court_to_camera_translation', 'reprojection_rms_640x360_px',
                    'world_to_court_yaw_radians', 'discarded_tilt_radians'):
            if key in camera:
                diagnostics['camera'][key] = np.asarray(camera.pop(key))
    metadata['sequences'] = {}
    for name, sequence in sequences.items():
        summary = dict(sequence['alignment_metadata'])
        arrays = {}
        for key in ('reconstructed_hip_midpoint_m', 'original_root_m', 'corrected_root_m'):
            if key in summary:
                arrays[key] = np.asarray(summary.pop(key))
        if 'ground_diagnostics' in summary:
            arrays['ground'] = summary.pop('ground_diagnostics')
        if 'ik_diagnostics' in summary:
            arrays['ik'] = summary.pop('ik_diagnostics')
        metadata['sequences'][str(name)] = summary
        if arrays:
            diagnostics['sequences'][str(name)] = arrays
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    if diagnostics['camera'] or diagnostics['sequences']:
        metadata['diagnostics_file'] = 'correction_diagnostics.pkl'
        joblib.dump(diagnostics, Path(out_dir) / metadata['diagnostics_file'])
    with (Path(out_dir) / 'args.yml').open('w') as stream:
        yaml.safe_dump(metadata, stream, sort_keys=False)


def detect_ground_contacts_with_feet(verts, stationary_probability, foot_indices,
                                     foot_joints, fps=30.):
    """Return strict stationary support for foot locking (legacy helper API)."""
    heights = np.stack([foot[:, :, 2].min(axis=1)
                        for foot in get_foot_vertices(verts, foot_indices)], axis=1)
    return detect_support(heights, stationary_probability, foot_joints, fps)


def correct_ground_height(verts, root_trans, fps=30., plot_results=True,
                          sequence_name="", out_dir=".", show_plots=True,
                          diagnostics=None, *, stationary_probability,
                          foot_indices, foot_joints):
    """Subtract contact-supported drift, preserving the original flight motion."""
    heights = np.stack([foot[:, :, 2].min(axis=1)
                        for foot in get_foot_vertices(verts, foot_indices)], axis=1)
    minimum = verts[:, :, 2].min(axis=1)
    drift, ground_diagnostics = fit_vertical_drift(
        heights, stationary_probability, foot_joints, minimum, fps=fps,
        pelvis_height=root_trans[:, 2])
    corrected = root_trans.copy()
    corrected[:, 2] -= drift
    support_frames = np.flatnonzero(ground_diagnostics['support_mask'].any(axis=1))
    plot_data = dict(time_coords=np.arange(len(verts))/fps,
                     original_heights=minimum, corrected_heights=minimum-drift,
                     valley_points=[(int(t), float(minimum[t])) for t in support_frames],
                     window_boundaries=[])
    if diagnostics is not None:
        diagnostics.update(plot_data)
        diagnostics['ground_diagnostics'] = ground_diagnostics
    if plot_results:
        create_ground_correction_plots(**plot_data, sequence_name=sequence_name,
                                       out_dir=out_dir, show=show_plots)
    return corrected


def limit_ik_mesh_penetration(pose, reference, minimum_height, clearance=.002):
    """Reduce leg edits that put the skinned mesh below the explicit floor.

    The already-grounded reference is feasible. Test progressively smaller
    rotation edits, and restore it exactly if none clears the floor. The caller
    recomputes all IK diagnostics from the accepted poses, including residuals.
    """
    from scipy.spatial.transform import Rotation

    output = pose.copy()
    frames = np.arange(len(pose))
    unsafe = minimum_height(output, frames) < clearance-1e-5
    limited = unsafe.copy()
    if not unsafe.any():
        return output, limited
    base = Rotation.from_rotvec(reference.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3)
    changed = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3)
    delta = Rotation.from_matrix((changed @ base.transpose(0, 1, 3, 2)).reshape(-1, 3, 3)).as_rotvec().reshape(-1, 24, 3)
    for iteration in range(1, 8):
        frames = np.flatnonzero(unsafe)
        if not len(frames):
            break
        rotations = (Rotation.from_rotvec((delta[frames]*.5**iteration).reshape(-1, 3)).as_matrix()
                     .reshape(-1, 24, 3, 3) @ base[frames])
        output[frames] = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 72)
        output[frames, :3] = reference[frames, :3]
        unsafe[frames] = minimum_height(output[frames], frames) < clearance-1e-5
    output[unsafe] = reference[unsafe]
    return output, limited


def create_ground_correction_plots(time_coords, original_heights, corrected_heights, 
                                  valley_points, window_boundaries, sequence_name,
                                  out_dir=".", show=True, original_root=None,
                                  corrected_root=None, fps=30.0, court_enabled=False,
                                  ik_diagnostics=None):
    """
    Create plots showing the ground correction process.
    
    Args:
        time_coords: Time coordinates for each frame
        original_heights: Original minimum Z-coordinates
        corrected_heights: Corrected minimum Z-coordinates
        valley_points: List of (frame_idx, height) tuples for detected valleys
        window_boundaries: List of (start_frame, end_frame) tuples for windows
        sequence_name: Name of the sequence for plot titles
        out_dir: Directory in which to save the plot
        show: Whether to display the plot interactively
    """
    if original_root is None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    else:
        fig = plt.figure(figsize=(17, 12), layout='constrained')
        grid = fig.add_gridspec(4, 3, width_ratios=(.85, 1.25, 1.25))
        ax1, ax2 = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 2])
        draw_xy_comparison(fig.add_subplot(grid[:2, 0]), fig.add_subplot(grid[1, 1]),
                           fig.add_subplot(grid[1, 2]), original_root, corrected_root,
                           fps, court_enabled)
        draw_ik_diagnostics(fig, grid, ik_diagnostics, fps)
    fig.suptitle(str(sequence_name), fontsize=11)
    
    # Plot 1: Original vs Corrected Heights
    ax1.plot(time_coords, original_heights, 'b-', label='Original Heights', alpha=0.7)
    ax1.plot(time_coords, corrected_heights, 'r-', label='Corrected Heights', alpha=0.7)
    
    # Mark valley points
    if valley_points:
        valley_times = [time_coords[idx] for idx, _ in valley_points]
        valley_heights = [height for _, height in valley_points]
        ax1.scatter(valley_times, valley_heights, c='green', s=30, label='Predicted support samples', zorder=5)
    
    # Mark window boundaries
    for start_frame, end_frame in window_boundaries:
        ax1.axvline(x=time_coords[start_frame], color='gray', linestyle='--', alpha=0.5)
        ax1.axvline(x=time_coords[end_frame-1], color='gray', linestyle='--', alpha=0.5)
    
    ax1.set_xlabel('Time (seconds)')
    ax1.set_ylabel('Height (Z-coordinate)')
    ax1.set_title('Ground heights (before IK)')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Height Difference
    height_diff = corrected_heights - original_heights
    ax2.plot(time_coords, height_diff, 'purple', label='Height Correction')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    # Mark window boundaries
    for start_frame, end_frame in window_boundaries:
        ax2.axvline(x=time_coords[start_frame], color='gray', linestyle='--', alpha=0.5)
        ax2.axvline(x=time_coords[end_frame-1], color='gray', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('Height Difference')
    ax2.set_title('Height correction applied (before IK)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    if original_root is None:
        fig.tight_layout()
    
    # Save the plot
    os.makedirs(out_dir, exist_ok=True)
    safe_name = str(sequence_name).replace("/", "_")
    plot_filename = os.path.join(out_dir, f"ground_correction_{safe_name}.png")
    fig.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Ground correction plot saved as: {plot_filename}")
    
    # Show the plot
    if show:
        plt.show()
    plt.close(fig)


def draw_ik_diagnostics(fig, grid, diagnostics, fps):
    """Show IK-only displacement and contact quality in centimeters."""
    summary_ax = fig.add_subplot(grid[2, 0])
    summary_ax.axis('off')
    if diagnostics is None:
        summary_ax.text(0, 1, 'IK diagnostics unavailable', va='top')
        return
    d = diagnostics
    times = np.arange(len(d['contact_mode'])) / fps
    modes = d['contact_mode']
    move_ax, error_ax = fig.add_subplot(grid[2, 1]), fig.add_subplot(grid[2, 2])
    mode_ax = fig.add_subplot(grid[3, 0])
    speed_axes = [fig.add_subplot(grid[3, 1]), fig.add_subplot(grid[3, 2])]
    lines = ['IK ' + ('ON' if d['summary']['enabled'] else 'OFF'),
             'Root XYZ / heading change: 0', '',
             'Foot move: mean / maximum (cm)']
    for side, (name, color) in enumerate((('Left', 'tab:blue'), ('Right', 'tab:orange'))):
        displacement = d['foot_change_m'][:, side] * 100
        move_ax.plot(times, displacement, color=color, label=name)
        error_ax.plot(times, d['anchor_residual_m'][:, side] * 100, color=color, label=name)
        limited = d['limited'][:, side]
        error_ax.scatter(times[limited], d['anchor_residual_m'][limited, side] * 100,
                         color=color, marker='x', label=f'{name} limited' if limited.any() else None)
        mode_ax.step(times, modes[:, side], where='mid', color=color, label=name, alpha=.8)
        # Exclude transitions and swing from sliding measurements; toe mode
        # selects the toe joint, while ankle/flat select the ankle joint.
        stable = np.r_[False, (modes[1:, side] != 0) &
                       (modes[1:, side] == modes[:-1, side])]
        ax = speed_axes[side]
        for key, label, style in (('speed_before_mps', 'Pre IK', '--'),
                                  ('speed_after_mps', 'Post IK', '-')):
            ax.plot(times, np.where(stable, d[key][:, side] * 100, np.nan),
                    style, label=label, linewidth=1.4)
        ax.set(title=f'{name} foot XY speed during contact', ylabel='Speed (cm/s)')
        lines.append(f'{name}: {displacement.mean():.2f} / {displacement.max():.2f}')
    lines += ['', 'Selected contact frames (L / R):',
              ' / '.join(str(int(n)) for n in (modes != 0).sum(axis=0)),
              'Limited frames (L / R): ' + ' / '.join(str(int(n)) for n in d['limited'].sum(axis=0)),
              '', 'Move = max ankle/toe 3D change.',
              'Mean includes all frames.',
              'Contacts are predictions.',
              'Speed omits swing / transitions.']
    summary_ax.text(0, 1, '\n'.join(lines), va='top', fontsize=9, linespacing=1.25)
    move_ax.set(title='IK foot displacement (post vs pre)', ylabel='3D change (cm)')
    error_ax.set(title='Distance remaining to contact anchor', ylabel='3D residual (cm)')
    mode_ax.set(title='Selected IK contact mode', yticks=[0, 1, 2, 3],
                yticklabels=['Swing', 'Ankle', 'Toe', 'Flat'], ylim=(-.2, 3.2))
    for ax in (move_ax, error_ax, mode_ax, *speed_axes):
        ax.set_xlabel('Time (s)')
        ax.set_xlim(times[0], times[-1])
        ax.legend(fontsize=8)
        ax.grid(alpha=.25)


def draw_xy_comparison(ax_xy, ax_x, ax_y, original, corrected, fps, court_enabled=True):
    """Shared court trajectory and coordinate/time comparisons for both CLIs."""
    label = 'GVHMR (fixed alignment)' if court_enabled else 'Original GVHMR'
    ax_xy.plot(original[:, 0], original[:, 1], '--', label=label, alpha=0.8)
    ax_xy.plot(corrected[:, 0], corrected[:, 1], label='Corrected')
    ax_xy.scatter(*corrected[0, :2], c='green', marker='o', label='Start')
    ax_xy.scatter(*corrected[-1, :2], c='red', marker='x', label='End')
    if court_enabled:
        w, l = COURT_WIDTH / 2, COURT_LENGTH / 2
        # Draw the player's half only; retain both trajectories in the bounds.
        baseline = -l if np.median(corrected[:, 1]) <= 0 else l
        ax_xy.plot([-w, w, w, -w, -w], [baseline, baseline, 0, 0, baseline], color='gray', alpha=0.6)
        ax_xy.plot([-w, w], [0, 0], color='black', label='Net')
        for x in (-8.23 / 2, 8.23 / 2):
            ax_xy.plot([x, x], [baseline, 0], color='gray', alpha=0.4)
        service = np.sign(baseline) * 6.4
        ax_xy.plot([-8.23 / 2, 8.23 / 2], [service, service], color='gray', alpha=0.4)
        ax_xy.plot([0, 0], [service, 0], color='gray', alpha=0.4)
    ax_xy.set(xlabel='X (m)', ylabel='Y (m)', title='Root XY trajectory')
    ax_xy.margins(.04)
    ax_xy.set_aspect('equal', adjustable='box')
    times = np.arange(len(original)) / fps
    for axis, ax, name in ((0, ax_x, 'X'), (1, ax_y, 'Y')):
        ax.plot(times, original[:, axis], '--', label=label)
        ax.plot(times, corrected[:, axis], label='Corrected')
        ax.set(xlabel='Time (s)', ylabel=f'{name} (m)', title=f'Root {name}: original vs corrected')
    for ax in (ax_xy, ax_x, ax_y):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)


@contextmanager
def smpl_robot_context(data_dir="data/smpl"):
    """Own temporary XML/geometry files and clean them up even on failure."""
    _setup_project_imports()
    from vid2player3d.uhc.smpllib.smpl_local_robot import Robot as LocalRobot

    robot_cfg = {
        "mesh": True,
        "model": "smpl",
        "body_params": {},
        "joint_params": {},
        "geom_params": {},
        "actuator_params": {},
    }
    with tempfile.TemporaryDirectory(prefix="vid3player-smpl-") as model_dir:
        robot = LocalRobot(
            robot_cfg,
            data_dir=data_dir,
            model_xml_path=os.path.join(model_dir, "smpl_mesh_humanoid_v1_convert.xml"),
        )
        try:
            yield robot
        finally:
            robot.clean_up()


def correct_smpl_sequence(smpl_data_entry, smpl_local_robot, fps=30.0,
                          plot_results=True, sequence_name="",
                          xy_context=None, out_dir=".", show_plots=True, disable_ik=False):
    """Reconstruct and correct a sequence for both conversion and visualization.

    ``trans`` is SMPL model translation; ``root_trans`` is the pelvis world
    position. Returned original/corrected vertices use the corresponding SMPL
    translations, while skeleton states must use ``corrected_root_trans``.
    """
    import torch
    from scipy.spatial.transform import Rotation as sRot
    from uhc.smpllib.smpl_parser import SMPL_BONE_ORDER_NAMES as joint_names
    from vid2player3d.poselib.poselib.skeleton.skeleton3d import SkeletonTree

    pose_aa = smpl_data_entry['pose_aa'].copy()
    trans = smpl_data_entry['trans_orig'].copy()
    beta = smpl_data_entry['beta'][:10].copy()
    gender = smpl_data_entry['gender']
    if isinstance(gender, np.ndarray):
        gender = gender.item()
    if isinstance(gender, bytes):
        gender = gender.decode("utf-8")
    if gender not in ("neutral", "male", "female"):
        raise ValueError(f"Unsupported gender: {gender!r}")
    gender_number, parser_attribute = {
        "neutral": (0, "smpl_parser_n"),
        "male": (1, "smpl_parser_m"),
        "female": (2, "smpl_parser_f"),
    }[gender]
    smpl_parser = getattr(smpl_local_robot, parser_attribute)

    mujoco_joint_names = [
        'Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee',
        'R_Ankle', 'R_Toe', 'Torso', 'Spine', 'Chest', 'Neck', 'Head', 'L_Thorax',
        'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder',
        'R_Elbow', 'R_Wrist', 'R_Hand',
    ]
    smpl_2_mujoco = [joint_names.index(name) for name in mujoco_joint_names]
    batch_size = pose_aa.shape[0]
    pose_aa = np.concatenate([pose_aa[:, :66], np.zeros((batch_size, 6))], axis=1)
    original_pose_aa = pose_aa.copy()
    diagnostics = {}
    xy_enabled = xy_context is not None and xy_context.get('enabled', False)
    alignment_metadata = {'xy_enabled': xy_enabled}

    with torch.no_grad():
        smpl_local_robot.load_from_skeleton(
            betas=torch.from_numpy(beta[None, :]), gender=[gender_number]
        )
        smpl_local_robot.write_xml()
        skeleton_tree = SkeletonTree.from_mjcf(smpl_local_robot.model_xml_path)
        pelvis_offset = skeleton_tree.local_translation[0].numpy()
        root_trans = trans + pelvis_offset
        verts, joints = smpl_parser.get_joints_verts(
            pose=torch.from_numpy(pose_aa),
            th_betas=torch.from_numpy(beta[None, :]),
            th_trans=torch.from_numpy(trans),
        )
        probabilities = (xy_context or {}).get('stationary_probability')
        if probabilities is None:
            raise ValueError('Vertical drift correction requires GVHMR stationary_probability, '
                             'including when IK is disabled')
        foot_indices = foot_vertex_indices(smpl_parser.lbs_weights.detach().cpu().numpy())
        corrected_root_trans = correct_ground_height(
            verts.numpy(), root_trans, fps=fps, plot_results=False, diagnostics=diagnostics,
            stationary_probability=probabilities, foot_indices=foot_indices,
            foot_joints=joints[:, [7, 10, 8, 11]].numpy(),
        )
        ground_diagnostics = diagnostics.pop('ground_diagnostics')
        alignment_metadata['ground'] = ground_diagnostics['summary']
        alignment_metadata['ground_diagnostics'] = {
            key: value for key, value in ground_diagnostics.items() if key != 'summary'}
        print('Vertical drift:', ground_diagnostics['summary'])
        comparison_root = root_trans.copy()
        comparison_verts = verts
        if xy_enabled:
            corrected_root_trans, pose_aa, comparison_root, hip_world = apply_camera_xy(
                root_trans, corrected_root_trans, joints.numpy(), pose_aa, xy_context)
            yaw0 = xy_context['yaw_rotation'][0]
            comparison_offset = comparison_root[0] - root_trans[0] @ yaw0.T
            comparison_verts = torch.from_numpy(verts.numpy() @ yaw0.T + comparison_offset)
            alignment_metadata.update(
                comparison_world_to_court_rotation=yaw0.tolist(),
                comparison_world_to_court_translation=comparison_offset.tolist(),
                comparison_note='Fixed first-frame yaw and XY registration, original Z retained',
                reconstructed_hip_midpoint_m=hip_world,
                original_root_m=root_trans,
                corrected_root_m=corrected_root_trans,
            )
        # Convert pelvis world position back to SMPL model translation.
        corrected_trans = corrected_root_trans - pelvis_offset
        corrected_verts, corrected_joints = smpl_parser.get_joints_verts(
            pose=torch.from_numpy(pose_aa),
            th_betas=torch.from_numpy(beta[None, :]),
            th_trans=torch.from_numpy(corrected_trans),
        )
        pre_ik_pose = pose_aa.copy()
        pre_ik_verts = corrected_verts.clone()
        ik_diagnostics = None
        probabilities = (xy_context or {}).get('stationary_probability')
        if probabilities is None and not disable_ik:
            raise ValueError('Contact IK requires stationary_probability in the correction context')
        if probabilities is not None:
            from uhc.utils.contact_ik import correct_contact_poses

            _, rest_joints = smpl_parser.get_joints_verts(
                pose=torch.zeros(1, 72), th_betas=torch.from_numpy(beta[None, :]),
                th_trans=torch.zeros(1, 3))
            # Use the body's actual skinning weights, not guessed vertex ranges.
            foot_heights = [pre_ik_verts[:, vertices, 2].min(dim=1)[0].numpy()
                            for vertices in foot_indices]

            def minimum_height(candidate, frames):
                mesh, _ = smpl_parser.get_joints_verts(
                    pose=torch.from_numpy(candidate), th_betas=torch.from_numpy(beta[None, :]),
                    th_trans=torch.from_numpy(corrected_trans[frames]))
                return mesh[:, :, 2].min(dim=1)[0].numpy()

            pose_aa, ik_diagnostics = correct_contact_poses(
                pose_aa, corrected_joints[:, 0].numpy(), rest_joints[0].numpy(),
                smpl_parser.parents[:24].cpu().numpy(), probabilities,
                np.stack(foot_heights, axis=1), fps=fps, enabled=not disable_ik,
                support_mask=ground_diagnostics['stationary_support_mask'], ground_clearance=.002,
                pose_validator=lambda candidate: limit_ik_mesh_penetration(
                    candidate, pre_ik_pose, minimum_height))
            # Root translation never enters the solver as an optimization variable.
            if not np.array_equal(pose_aa[:, :3], pre_ik_pose[:, :3]):
                raise RuntimeError('Contact IK unexpectedly changed root orientation')
            corrected_verts, _ = smpl_parser.get_joints_verts(
                pose=torch.from_numpy(pose_aa), th_betas=torch.from_numpy(beta[None, :]),
                th_trans=torch.from_numpy(corrected_trans))
            alignment_metadata['ik'] = ik_diagnostics['summary']
            alignment_metadata['ik_diagnostics'] = {
                key: value for key, value in ik_diagnostics.items() if key != 'summary'}
            print('Contact IK:', ik_diagnostics['summary'])
        else:
            alignment_metadata['ik'] = {'enabled': False, 'contact_source': 'unavailable'}
        mesh_minimum = corrected_verts[:, :, 2].min(dim=1)[0].numpy()
        if float(mesh_minimum.min()) < .002-1e-5:
            raise RuntimeError('Final skinned mesh violates the explicit floor constraint')
        alignment_metadata['ground']['minimum_final_mesh_height_m'] = float(mesh_minimum.min())

    pose_quat = sRot.from_rotvec(pose_aa.reshape(-1, 3)).as_quat().reshape(
        batch_size, 24, 4
    )[..., smpl_2_mujoco, :]
    if plot_results:
        create_ground_correction_plots(
            **diagnostics, sequence_name=sequence_name, out_dir=out_dir, show=show_plots,
            original_root=comparison_root, corrected_root=corrected_root_trans,
            fps=fps, court_enabled=xy_enabled, ik_diagnostics=ik_diagnostics,
        )

    return {
        "pose_aa": pose_aa,
        "pose_quat": pose_quat,
        "beta": beta,
        "gender": gender,
        "fps": fps,
        "skeleton_tree": skeleton_tree,
        "trans": trans,
        "root_trans": root_trans,
        "verts": verts,
        "corrected_trans": corrected_trans,
        "corrected_root_trans": corrected_root_trans,
        "corrected_verts": corrected_verts,
        "pre_ik_verts": pre_ik_verts,
        "pre_ik_pose_aa": pre_ik_pose,
        "ik_diagnostics": ik_diagnostics,
        "original_pose_aa": original_pose_aa,
        "foot_indices": foot_indices,
        "ground_diagnostics": ground_diagnostics,
        "comparison_root_trans": comparison_root,
        "comparison_verts": comparison_verts,
        "alignment_metadata": alignment_metadata,
    }


def build_motion_output(sequence, seq_name, seq_idx, beta_idx):
    """Build simulation and render outputs using consistent corrected positions."""
    import torch
    from vid2player3d.poselib.poselib.skeleton.skeleton3d import SkeletonMotion, SkeletonState

    frame_count = len(sequence['pose_aa'])
    if frame_count < 2:
        raise ValueError("At least two frames are required for velocities")
    frames = slice(None)
    corrected_trans = sequence['corrected_trans'][frames]
    corrected_root_trans = sequence['corrected_root_trans'][frames]
    verts = sequence['corrected_verts'][frames]
    state = SkeletonState.from_rotation_and_root_translation(
        sequence['skeleton_tree'],
        torch.from_numpy(sequence['pose_quat'][frames]),
        torch.from_numpy(corrected_root_trans),
        is_local=True,
    )
    motion_out = SkeletonMotion.from_skeleton_state(state, fps=sequence['fps']).to_dict()
    motion_out.update({
        'seq_name': seq_name,
        'seq_idx': seq_idx,
        'trans': corrected_trans,
        'root_trans': corrected_root_trans,
        'pose_aa': sequence['pose_aa'][frames],
        'beta': sequence['beta'],
        'beta_idx': beta_idx,
        'gender': sequence['gender'],
        'min_verts_h': 0.0,  # Already in the explicit court-floor frame, including flights.
        'ground_reference_z': 0.0,
        'body_scale': 1.0,
        '__name__': "SkeletonMotion",
    })
    render_data = {'verts': verts.clone(), 'fps': sequence['fps']}
    return motion_out, render_data


def _setup_project_imports():
    # Existing project modules use both repository-qualified and local imports.
    project_dir = Path(__file__).resolve().parents[2]
    for directory in (project_dir, project_dir.parent):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _setup_project_imports()
    # Isaac Gym must initialize before torch, including the CUDA preflight.
    from vid2player3d.embodied_pose.utils.motion_lib import MotionLib
    import torch

    if args.verbose:
        if args.disable_xy_correction:
            parser.error('--verbose court video requires XY correction; remove --disable_xy_correction')
        from vid2player3d.uhc.utils.debug_court_video import require_cuda_renderer, save_corrected_court_video
        require_cuda_renderer()
    if args.num_motion_libs < 1:
        raise ValueError("num_motion_libs must be positive")
    if args.num_seq is not None and args.num_seq < 1:
        raise ValueError("num_seq must be positive")
    num_seq = args.num_seq
    num_motion_libs = args.num_motion_libs

    os.makedirs(args.out_dir, exist_ok=True)
    marker = Path(args.out_dir) / '.ground_v2_complete'
    if marker.exists():
        marker.unlink()
    amass_data, xy_context, provenance = load_correction_inputs(
        args.gvhmr_dir, args.tennisproject_data, args.disable_xy_correction, args.disable_ik_correction)
    completed = {}
    save_correction_metadata(args.out_dir, args, provenance, completed)
    info = joblib.load('data/misc/smpl_body_info.pkl')

    # body_shapes
    all_beta = [x['beta'][:10] for x in amass_data.values()]
    _, index = np.unique([",".join([f"{x:.6f}" for x in beta]) for beta in all_beta], return_index=True)
    index.sort()
    beta_arr = [all_beta[i] for i in index]
    beta_mapping = dict()
    for i, beta in enumerate(beta_arr):
        key = ",".join([f"{x:.6f}" for x in beta])
        beta_mapping[key] = i
    print(f'AMASS data has {len(beta_mapping)} unique body shapes!')
    joblib.dump({'beta_arr': beta_arr, 'beta_mapping': beta_mapping}, f'{args.out_dir}/shape_data.pkl')

    sequences = np.array(list(amass_data.keys()))
    if num_seq is not None:
        sequences = sequences[:num_seq]

    seq_mapping = {seq_name.item(): seq_idx for seq_idx, seq_name in enumerate(sequences)}
    motion_lib_seq_arr = np.array_split(sequences, num_motion_libs)

    seq_name_splits = {}
    for i, seq_arr in enumerate(motion_lib_seq_arr):
        seq_name_splits[i] = [seq_name.item()[2:] for seq_name in seq_arr]
    joblib.dump(seq_name_splits, f'{args.out_dir}/seq_name_splits.pkl')
    with smpl_robot_context() as smpl_local_robot:
        for i, motion_lib_seqs in enumerate(tqdm(motion_lib_seq_arr)):
            motion_lib_input_dict = {}
            render_data_dict = {}
            for key_name in motion_lib_seqs:
                key_name = key_name.item()
                print(f"Applying ground correction for sequence {key_name}")
                sequence = correct_smpl_sequence(
                    amass_data[key_name], smpl_local_robot, sequence_name=key_name, fps=provenance["fps"],
                    xy_context=xy_context, out_dir=args.out_dir,
                    show_plots=not (args.no_show or args.verbose),
                    disable_ik=args.disable_ik_correction,
                )
                completed[key_name] = {'alignment_metadata': sequence['alignment_metadata']}
                save_correction_metadata(args.out_dir, args, provenance, completed)
                beta_key = ",".join(f"{x:.6f}" for x in sequence['beta'])
                motion_out, render_data = build_motion_output(
                    sequence, key_name, seq_mapping[key_name], beta_mapping[beta_key],
                )
                motion_lib_input_dict[key_name] = motion_out
                render_data_dict[key_name] = render_data

                if args.verbose:
                    smpl_parser = getattr(smpl_local_robot, {
                        'neutral': 'smpl_parser_n', 'male': 'smpl_parser_m',
                        'female': 'smpl_parser_f',
                    }[sequence['gender']])
                    video_metadata = save_corrected_court_video(
                        render_data['verts'], smpl_parser.faces, render_data['fps'],
                        Path(args.out_dir) / (Path(key_name).name + '_corrected_court.mp4'),
                        COURT_WIDTH, COURT_LENGTH,
                        comparison_verts=sequence['comparison_verts'],
                        source_start_frame=provenance['source']['start_frame'],
                        comparison_mode='ghost',
                    )
                    sequence['alignment_metadata']['debug_video'] = video_metadata
                    ik_video_metadata = save_corrected_court_video(
                        render_data['verts'], smpl_parser.faces, render_data['fps'],
                        Path(args.out_dir) / (Path(key_name).name + '_ik_comparison.mp4'),
                        COURT_WIDTH, COURT_LENGTH,
                        comparison_verts=sequence['pre_ik_verts'],
                        ik_diagnostics=sequence['ik_diagnostics'],
                        source_start_frame=provenance['source']['start_frame'],
                    )
                    sequence['alignment_metadata']['debug_video_ik'] = ik_video_metadata
                    save_correction_metadata(args.out_dir, args, provenance, completed)

            if not motion_lib_input_dict:
                continue
            motion_lib = MotionLib(
                motion_file=motion_lib_input_dict,
                dof_body_ids=info['dof_body_ids'],
                dof_offsets=info['dof_offsets'],
                key_body_ids=info['key_body_ids'],
                device='cpu',
                clean_up=True,
            )
            torch.save(motion_lib, f"{args.out_dir}/mlib_part_{i:05d}.pth")
            render_pkl_path = f"{args.out_dir}/mlib_part_{i:05d}_render.pkl"
            joblib.dump(render_data_dict, render_pkl_path)
            print(f"Saved render data to {render_pkl_path}")
            del motion_lib

    # Versioned only after all requested libraries and metadata are saved.
    # Older markers must not make the batch script silently reuse v1 outputs.
    marker.write_text('2\n')


if __name__ == "__main__":
    main()
