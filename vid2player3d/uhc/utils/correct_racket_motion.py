#!/usr/bin/env python3
"""Correct one grounded MotionLib video without changing its file format.

Run in the vid2player3d environment (Isaac Gym is needed by the MotionLib
loader, but no simulator is created). Only load trusted project pickle files.
No original videos, GVHMR outputs, inference models, or training are used.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[2]
for directory in (PROJECT, PROJECT.parent):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


def fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return dict(path=str(path), size_bytes=path.stat().st_size, sha256=digest.hexdigest())


def load_configuration(value):
    """Built-in fixed semi-western profile or a small YAML settings override."""
    import yaml
    from uhc.utils.racket_motion_correction import CorrectionSettings
    if value == 'fixed_semi_western':
        return CorrectionSettings(), {}
    path = Path(value).resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or set(data)-{'settings', 'assets'}:
        raise ValueError('Config accepts only settings and assets mappings')
    settings = CorrectionSettings(**data.get('settings', {}))
    assets = data.get('assets', {})
    if not isinstance(assets, dict) or set(assets)-{'left', 'right'}:
        raise ValueError('assets must map left/right to racket asset XML paths')
    return settings, {hand: str((path.parent / asset).resolve()) for hand, asset in assets.items()}


def plot_metrics(diagnostics, report, destination):
    """Replot from cached diagnostics; never imports the solver or simulator."""
    import numpy as np
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / f'vid3player-matplotlib-{os.getuid()}'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if isinstance(diagnostics, (str, Path)):
        with np.load(diagnostics, allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
    else:
        arrays = diagnostics
    if isinstance(report, (str, Path)):
        report = json.loads(Path(report).read_text())
    t = arrays['time_s']
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    before, after = 'tab:blue', 'tab:orange'
    if report.get('effective_hand') == 'unknown':
        for ax in axes:
            ax.text(.5, .5, 'Unknown anatomical hand — motion retained unchanged',
                    transform=ax.transAxes, ha='center')
        if len(t):
            axes[-1].set_xlim(t[0], t[-1])
    else:
        for label, color in (('before', before), ('after', after)):
            axes[0].plot(t, arrays[f'face_angle_{label}_deg'], color=color, label=label.title(), lw=1.1)
            axes[1].plot(t, arrays[f'joint_violation_{label}_deg'], color=color, label=label.title(), lw=1.1)
        active = arrays['orientation_weight'] > .1
        axes[0].fill_between(t, 0, arrays['cone_deg'], where=active, color='green', alpha=.13,
                             label='Preferred cone during attack hypotheses')
        axes[0].set_ylim(0, 92)
        for k, name in enumerate(('Shoulder', 'Forearm', 'Wrist')):
            axes[2].plot(t, arrays['correction_deg'][:, k], label=name, lw=1.1)
        axes[3].plot(t, arrays['wrist_displacement_m']*100, label='Wrist', lw=1.1)
        axes[3].plot(t, arrays['head_displacement_m']*100, label='Racket head', lw=1.1)
        settings = report['settings']
        axes[3].axhline(settings['wrist_displacement_m']*100, color='tab:blue', ls=':', lw=.9)
        budget = np.where(arrays['orientation_weight'] > .5, settings['contact_head_displacement_m'],
                          settings['head_displacement_m'])
        axes[3].plot(t, budget*100, color='tab:orange', ls=':', lw=.9)
        for ax in axes:
            ax.legend(loc='upper right', fontsize=8)
    for ax, label in zip(axes, ('Face/net-axis angle (°)', 'Max arm limit violation (°)',
                               'Joint correction (°)', 'Path displacement (cm)')):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[-1].set_xlabel('Motion time (s)')
    summary = report.get('interval_summary', {})
    fig.suptitle(f"{report['sequence']} — {report['effective_hand']}\n"
                 f"Intervals: {summary.get('accepted', 0)} accepted, {summary.get('partial', 0)} partial, "
                 f"{summary.get('unchanged', 0)} unchanged; attack timing is kinematic")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def validate_library(motion):
    import numpy as np
    if len(motion._motion_seq_names) != 1 or int(motion._motion_num_frames.sum()) != len(motion.lrs):
        raise ValueError('Process one video with exactly one sequence per invocation')
    if hasattr(motion, '_motions') or hasattr(motion, '_motion_aa'):
        raise ValueError('Expected a cleaned MotionLib such as motion_lib_4 (no retained pose caches)')
    if (motion._num_dof != 69 or list(motion._dof_body_ids) != list(range(1, 24))
            or list(motion._dof_offsets) != list(range(0, 70, 3))):
        raise ValueError('Expected the original 24-body / 69-DOF MuJoCo layout')
    if int(motion.length_starts[0]) != 0 or int(motion._motion_num_frames[0]) != len(motion.lrs):
        raise ValueError('Inconsistent sequence boundaries')
    for key in ('lrs', 'grs', 'gts', 'grvs', 'gravs', 'dvs'):
        if not np.isfinite(getattr(motion, key).cpu().numpy()).all():
            raise ValueError('Nonfinite source tensor: '+key)


def update_library(original, sequence, output_q, edited_ids):
    """Copy the real MotionLib, preserving every unmodified tensor bit-for-bit."""
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    result = copy.deepcopy(original)
    position, rotation = sequence.geometry(output_q)
    changed = np.any(output_q != sequence.local_xyzw, axis=(0, 2))
    descendants = changed.copy()
    for joint in range(1, len(descendants)):
        descendants[joint] |= descendants[sequence.parents[joint]]
    if any(changed[j] for j in set(range(24))-set(edited_ids)):
        raise ValueError('Solver edited a protected joint')
    for joint in np.flatnonzero(changed):
        result.lrs[:, joint] = torch.as_tensor(output_q[:, joint], dtype=original.lrs.dtype)
        # MotionLib velocities are log(inv(local[t])*local[t+1])/dt, final repeated.
        q = result.lrs[:, joint].numpy()
        velocity = (Rotation.from_quat(q[:-1]).inv() * Rotation.from_quat(q[1:])).as_rotvec()*sequence.fps
        velocity = np.concatenate((velocity, velocity[-1:]))
        result.dvs[:, (joint-1)*3:joint*3] = torch.as_tensor(velocity, dtype=original.dvs.dtype)
    for joint in np.flatnonzero(descendants):
        q = Rotation.from_matrix(rotation[:, joint]).as_quat()
        q *= np.where((q*original.grs[:, joint].numpy()).sum(-1) < 0, -1., 1.)[:, None]
        result.grs[:, joint] = torch.as_tensor(q, dtype=original.grs.dtype)
        result.gts[:, joint] = torch.as_tensor(position[:, joint], dtype=original.gts.dtype)
    return result


def validate_skin_floor(source, sequence, corrected, motion, device, batch_size=64):
    """Check skin deltas against a source render cache without exporting that cache."""
    import joblib
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from uhc.smpllib.smpl_parser import SMPL_Parser, SMPL_BONE_ORDER_NAMES
    cache = joblib.load(source)
    name = str(motion._motion_seq_names[0])
    if set(cache) != {name} or set(cache[name]) != {'verts', 'fps'}:
        raise ValueError('Unexpected render cache structure')
    vertices = cache[name]['verts']
    if tuple(vertices.shape) != (len(corrected), 6890, 3):
        raise ValueError('Render cache frame count or mesh topology differs')
    changed = np.flatnonzero(np.any(corrected != sequence.local_xyzw, axis=(1, 2)))
    if not len(changed):
        return dict(checked_frames=0, minimum_height_change_m=0.)
    order = [sequence.joint_names.index(n) for n in SMPL_BONE_ORDER_NAMES]
    body = motion._motion_bodies[0].numpy()
    gender = {0: 'neutral', 1: 'male', 2: 'female'}[int(body[0])]
    model = SMPL_Parser(str(PROJECT / 'data/smpl'), gender=gender).to(device)
    beta = torch.tensor(body[None, 1:11], device=device)
    scale = float(motion._motion_body_scales[0])
    original_vertices = vertices.detach().cpu().numpy() if isinstance(vertices, torch.Tensor) else vertices
    updated = original_vertices.copy()
    with torch.no_grad():
        for begin in range(0, len(changed), batch_size):
            frames = changed[begin:begin+batch_size]
            posed = []
            for quaternions in (sequence.local_xyzw, corrected):
                pose = Rotation.from_quat(quaternions[frames][:, order].reshape(-1, 4)).as_rotvec().reshape(-1, 72)
                verts, _ = model.get_joints_verts(
                    torch.tensor(pose, dtype=torch.float32, device=device), beta,
                    root_trans=torch.tensor(sequence.root[frames], dtype=torch.float32, device=device),
                    root_scale=torch.full((len(frames),), scale, device=device))
                posed.append(verts.cpu().numpy())
            updated[frames] += posed[1]-posed[0]
    minimum_change = updated.min(axis=1)[:, 2] - original_vertices.min(axis=1)[:, 2]
    if minimum_change.min() < -.001-1e-5:
        raise ValueError('Corrected skin introduces more than 1 mm of additional ground penetration; no output published')
    return dict(checked_frames=int(len(changed)), minimum_height_change_m=float(minimum_change.min()))


def validate_saved(path, original, expected, sequence, edited_ids):
    """Use the actual MotionLib consumer, including fractional interpolation."""
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    loaded = torch.load(path, map_location='cpu', weights_only=False)
    if type(loaded) is not type(original) or set(vars(loaded)) != set(vars(expected)):
        raise ValueError('Saved MotionLib type or fields changed')
    for key, value in vars(original).items():
        other = getattr(loaded, key)
        if isinstance(value, torch.Tensor):
            if value.shape != other.shape or value.dtype != other.dtype:
                raise ValueError('Tensor layout changed: '+key)
            torch.testing.assert_close(other, getattr(expected, key), rtol=0, atol=0)
    for key in ('grvs', 'gravs', '_motion_bodies', '_motion_body_scales', '_motion_min_verts_h',
                '_motion_fps', '_motion_num_frames', '_motion_weights', 'length_starts'):
        torch.testing.assert_close(getattr(loaded, key), getattr(original, key), rtol=0, atol=0)
    protected = sorted(set(range(24))-set(edited_ids))
    torch.testing.assert_close(loaded.lrs[:, protected], original.lrs[:, protected], rtol=0, atol=0)
    torch.testing.assert_close(loaded.gts[:, :15], original.gts[:, :15], rtol=0, atol=0)
    if loaded._motion_handedness != expected._motion_handedness:
        raise ValueError('Saved handedness disagrees with resolved annotation')
    if loaded._motion_seq_names != original._motion_seq_names:
        raise ValueError('Sequence identity changed')
    # FK validates serialized float32 rotations rather than the float64 candidate.
    position, world = sequence.geometry(loaded.lrs.numpy())
    if np.max(abs(position-loaded.gts.numpy())) > 2e-5:
        raise ValueError('Saved positions disagree with local rotations')
    stored_world = Rotation.from_quat(loaded.grs.numpy().reshape(-1, 4)).as_matrix().reshape(world.shape)
    if np.max(abs(world-stored_world)) > 2e-5:
        raise ValueError('Saved global rotations disagree with local rotations')
    for joint in edited_ids:
        if torch.equal(loaded.lrs[:, joint], original.lrs[:, joint]):
            continue
        q = loaded.lrs[:, joint].numpy()
        expected_velocity = (Rotation.from_quat(q[:-1]).inv()*Rotation.from_quat(q[1:])).as_rotvec()*sequence.fps
        np.testing.assert_allclose(loaded.dvs[:-1, (joint-1)*3:joint*3], expected_velocity, atol=1e-5)
    times = torch.tensor([0., .37*float(loaded._motion_lengths[0]), float(loaded._motion_lengths[0])])
    states = loaded.get_motion_state(torch.zeros(3, dtype=torch.long), times,
                                     return_rigid_body=True, adjust_height=False)
    if not all(torch.isfinite(v).all() for v in states if isinstance(v, torch.Tensor)):
        raise ValueError('Saved MotionLib interpolation returned nonfinite state')


def write_motion_folder(source, part, staging, motion, result, sequence, corrected, edited_ids, effective, device):
    import torch
    skin_report = None
    # Explicit low-level companion allowlist. No source observations or media.
    for filename in ('args.yml', 'shape_data.pkl', 'seq_name_splits.pkl'):
        path = source/filename
        if path.is_file():
            shutil.copy2(path, staging/filename)
    for render in source.glob('mlib_part_*_render.pkl'):
        skin_report = validate_skin_floor(render, sequence, corrected, motion, device)
    # Unknown inputs can remain byte-identical only if metadata is already embedded.
    if effective == 'unknown' and getattr(motion, '_motion_handedness', None) == result._motion_handedness:
        shutil.copy2(part, staging/part.name)
    else:
        torch.save(result, staging/part.name)
    validate_saved(staging/part.name, motion, result, sequence, edited_ids)
    return skin_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, help='One grounded MotionLib video folder')
    parser.add_argument('--out-dir', type=Path, required=True, help='Root for <clip>/ outputs; handedness is recorded in report.json')
    parser.add_argument('--cfg', default='fixed_semi_western', help='Built-in profile or YAML configuration path')
    parser.add_argument('--unknown-hand', choices=['left', 'right'])
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--verbose', action='store_true', help='Also render a small root-anchored comparison MP4')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--replot', type=Path, help='Existing diagnostics folder; only regenerate metrics.png')
    args = parser.parse_args(argv)
    if args.replot:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        plot_metrics(args.replot/'diagnostics.npz', args.replot/'report.json', args.out_dir/'metrics.png')
        return args.out_dir
    if args.video is None:
        parser.error('--video is required unless --replot is used')
    if args.cpu_threads < 1:
        parser.error('--cpu-threads must be positive')
    source = args.video.resolve()
    output_root = args.out_dir.resolve()
    if source == output_root or source in output_root.parents or output_root in source.parents:
        parser.error('Input and output must be separate, non-nested directories')
    parts = sorted(source.glob('mlib_part_*.pth'))
    if len(parts) != 1:
        parser.error('Expected one MotionLib part for one video')
    # Import Gym before torch, as required by the existing MotionLib implementation.
    from isaacgym import gymapi  # noqa: F401
    import numpy as np
    import torch
    import yaml
    from embodied_pose.utils.handedness import attach_metadata, compact_record
    from uhc.utils.racket_motion_correction import (
        sequence_from_arrays, load_profile, correct_sequence, correction_metrics)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda') or device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('Select an available CPU or CUDA device')
    started = perf_counter()
    settings, assets = load_configuration(args.cfg)
    motion = torch.load(parts[0], map_location='cpu', weights_only=False)
    validate_library(motion)
    metadata = yaml.safe_load((source/'args.yml').read_text())
    name = str(motion._motion_seq_names[0])
    if (metadata.get('sequence_name') != name or metadata.get('frame_count') != len(motion.lrs)
            or not np.isclose(metadata.get('fps', 0), float(motion._motion_fps[0]))):
        raise ValueError('Motion and args.yml identity, frame count, or FPS disagree')
    coordinates = metadata.get('coordinate_system', {})
    if (metadata.get('xy_enabled') is not True or coordinates.get('z') != 'up'
            or coordinates.get('y') != 'toward far baseline' or coordinates.get('units') != 'meters'):
        raise ValueError('Correction requires confirmed meter-scale court alignment and Z-up')
    # attach_metadata changes only a copy; original input state stays available for comparison.
    hand_probe = copy.deepcopy(motion)
    annotation = attach_metadata(hand_probe, parts[0])[0]
    effective = annotation['handedness']
    if effective == 'unknown' and args.unknown_hand:
        effective = args.unknown_hand
    destination = output_root/source.name
    if destination.exists():
        raise ValueError('Output already exists; choose a fresh --out-dir: '+str(destination))
    sequence = sequence_from_arrays(motion.lrs.numpy(), motion.grs.numpy(), motion.gts.numpy(),
                                     float(motion._motion_fps[0]))
    report = dict(schema_version=1, sequence=name, effective_hand=effective,
                  original_handedness=annotation, audit_only=args.audit_only,
                  arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  settings=asdict(settings), inputs=[fingerprint(parts[0]), fingerprint(source/'args.yml'),
                                                     fingerprint(Path(__file__)),
                                                     fingerprint(Path(__file__).with_name('racket_motion_correction.py'))])
    if args.cfg != 'fixed_semi_western':
        report['inputs'].append(fingerprint(args.cfg))
    for sidecar in (source/'handedness/handedness.json', source/'handedness.json'):
        if sidecar.exists():
            report['inputs'].append(fingerprint(sidecar))
    if effective == 'unknown':
        corrected = sequence.local_xyzw.copy()
        arrays = dict(time_s=np.arange(len(corrected))/sequence.fps)
        report.update(status='skipped_unknown_hand', changed_frames=0, interval_summary=dict(accepted=0, partial=0, unchanged=1))
        edited_ids = []
    else:
        profile = load_profile(effective, assets.get(effective))
        report['inputs'].append(fingerprint(profile.asset_path))
        edited_ids = [sequence.joint_names.index(n) for n in profile.joints]
        if args.audit_only:
            from uhc.utils.racket_motion_correction import attack_envelope
            net = np.array([0., 1. if np.median(sequence.root[:, 1]) < 0 else -1., 0.])
            weight, cone, support, events = attack_envelope(sequence, profile, settings, net)
            corrected = sequence.local_xyzw.copy()
            arrays = correction_metrics(sequence, profile, corrected, corrected, weight, cone)
            arrays['support_hand_active'] = support
            report.update(status='audit_only', changed_frames=0, events=events, windows=[])
        else:
            print(f'Correcting {name}: {len(sequence.root)} frames, {effective} hand', flush=True)
            corrected, arrays, solve_report = correct_sequence(
                sequence, profile, settings, str(device), progress=lambda w: print(
                    f"  frames [{w['start']}, {w['end']}): "
                    f"{'feasible' if w['accepted'] else 'retained previous'}; {w['message']}", flush=True))
            report.update(solve_report, status='corrected' if solve_report['changed_frames'] else 'unchanged')
        active = arrays['orientation_weight'] > .1
        before, after = arrays['face_angle_before_deg'], arrays['face_angle_after_deg']
        # Summarize contiguous output intervals, rather than overlapping solver windows.
        changed = np.linalg.norm(arrays['correction_rotvec'], axis=(1, 2)) > 1e-8
        boundaries = np.flatnonzero(np.diff(np.r_[False, changed, False]))
        counts = dict(accepted=0, partial=0, unchanged=0)
        intervals = []
        for begin, end in zip(boundaries[::2], boundaries[1::2]):
            attack = active[begin:end]
            inside = after[begin:end] <= arrays['cone_deg'][begin:end]+1e-3
            kind = 'accepted' if not attack.any() or inside[attack].all() else 'partial'
            counts[kind] += 1
            intervals.append(dict(start=int(begin), end=int(end), status=kind))
        unchanged = ~changed
        counts['unchanged'] = int(np.sum(np.diff(np.r_[False, unchanged, False].astype(int)) == 1))
        report.update(interval_summary=counts, intervals=intervals)
    result = update_library(motion, sequence, corrected, edited_ids)
    result._motion_handedness = copy.deepcopy(hand_probe._motion_handedness)
    if effective != annotation['handedness']:
        override = compact_record(dict(annotation, handedness=effective, status='overridden',
                                       reason='Explicit correction --unknown-hand assignment', agreement=None))
        result._motion_handedness = [override]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.racket-correction-', dir=destination.parent) as temporary:
        staging = Path(temporary)
        try:
            if not args.audit_only:
                report['skin_floor_check'] = write_motion_folder(
                    source, parts[0], staging, motion, result, sequence, corrected,
                    edited_ids, effective, str(device))
            if args.verbose:
                from uhc.utils.racket_motion_video import write_comparison_video
                video_started = perf_counter()
                print('Rendering root-anchored racket comparison video', flush=True)
                report['video'] = write_comparison_video(
                    staging/'comparison.mp4', motion, sequence, corrected,
                    profile if effective != 'unknown' else None, str(device))
                report['video']['elapsed_s'] = perf_counter()-video_started
        except Exception as error:
            # Preserve expensive IK results even if render/serialization validation
            # fails. Publish diagnostics ONLY, never a usable-looking partial lib.
            failure = destination.with_name(destination.name+'.failed')
            attempt = 1
            while failure.exists():
                attempt += 1
                failure = destination.with_name(destination.name+f'.failed-{attempt}')
            with tempfile.TemporaryDirectory(prefix='.racket-failed-', dir=destination.parent) as failed_tmp:
                failed_stage = Path(failed_tmp)
                report.update(status='output_validation_failed', error=str(error), elapsed_s=perf_counter()-started)
                np.savez_compressed(failed_stage/'diagnostics.npz', **arrays)
                (failed_stage/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
                plot_metrics(arrays, report, failed_stage/'metrics.png')
                failed_stage.rename(failure)
            raise RuntimeError(f'No corrected motion published; cached diagnostics: {failure}') from error
        report['effective_handedness_metadata'] = result._motion_handedness[0]
        report['elapsed_s'] = perf_counter()-started
        np.savez_compressed(staging/'diagnostics.npz', **arrays)
        (staging/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        plot_metrics(arrays, report, staging/'metrics.png')
        staging.rename(destination)
    print(f"{report['status']}: {report['changed_frames']} changed frames; {destination}", flush=True)
    return destination


if __name__ == '__main__':
    main()
