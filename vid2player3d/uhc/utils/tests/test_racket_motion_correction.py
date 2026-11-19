"""Geometric and serialization regressions for the offline racket correction."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from uhc.utils.racket_motion_correction import (
    ArmProblem, BODY_NAMES, BODY_PARENTS, CorrectionSettings, MotionSequence,
    attack_envelope, correct_sequence, load_profile, sequence_from_arrays,
)


def example(hand='right', frames=18, wrist_x=-25):
    profile = load_profile(hand)
    xml = ET.parse(profile.asset_path)
    offsets = np.asarray([np.fromstring(xml.find('.//body[@name="'+name+'"]').get('pos'), sep=' ')
                          for name in BODY_NAMES])
    offsets[0] = 0
    q = np.tile([0., 0., 0., 1.], (frames, 24, 1))
    q[:, 0] = Rotation.from_euler('x', 90, degrees=True).as_quat()
    wrist = BODY_NAMES.index(profile.joints[-1])
    q[:, wrist] = Rotation.from_euler('x', wrist_x, degrees=True).as_quat()
    sequence = MotionSequence(q, np.tile([0., -12., 1.], (frames, 1)), offsets,
                              np.array(BODY_PARENTS), tuple(BODY_NAMES), 30.)
    return sequence, profile


class GeometryTests(unittest.TestCase):
    def test_both_assets_use_anatomical_attachment_and_actual_limits(self):
        right, left = load_profile('right'), load_profile('left')
        np.testing.assert_allclose(right.head_offset, [-.5, 0, 0])
        np.testing.assert_allclose(left.head_offset, [.5, 0, 0])
        self.assertEqual(left.joints[-1], 'L_Wrist')
        self.assertAlmostEqual(np.degrees(right.lower[2, 0]), -10)
        self.assertAlmostEqual(np.degrees(left.lower[2, 0]), -90)

    def test_native_geometry_recovery_and_inconsistent_skeleton_rejection(self):
        sequence, _ = example()
        pos, rot = sequence.geometry()
        global_q = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(-1, 24, 4)
        restored = sequence_from_arrays(sequence.local_xyzw, global_q, pos, 30)
        np.testing.assert_allclose(restored.offsets, sequence.offsets, atol=1e-12)
        pos[4, 22, 1] += .01
        with self.assertRaisesRegex(ValueError, 'consistent rigid skeleton'):
            sequence_from_arrays(sequence.local_xyzw, global_q, pos, 30)

    def test_walking_does_not_activate_orientation_even_if_face_is_bad(self):
        sequence, profile = example(wrist_x=0)
        sequence.root[:, 1] += np.linspace(0, .4, len(sequence.root))
        weight, _, _, events = attack_envelope(sequence, profile, CorrectionSettings(), np.array([0, 1, 0]))
        self.assertFalse(weight.any())
        self.assertEqual(events, [])
        output, _, report = correct_sequence(sequence, profile)
        np.testing.assert_array_equal(output, sequence.local_xyzw)
        self.assertEqual(report['changed_frames'], 0)

    def test_feasibility_repair_preserves_shape_root_other_joints_and_path(self):
        for hand, wrist_x in [('right', -25), ('left', 25)]:
            with self.subTest(hand=hand):
                sequence, profile = example(hand, wrist_x=wrist_x)
                original = copy.deepcopy(sequence)
                output, metrics, report = correct_sequence(sequence, profile)
                self.assertGreater(report['changed_frames'], 0)
                self.assertEqual(report['joint_limit_frames_after'], 0)
                self.assertEqual(output.shape, sequence.local_xyzw.shape)
                ids = [BODY_NAMES.index(n) for n in profile.joints]
                protected = sorted(set(range(24))-set(ids))
                np.testing.assert_array_equal(output[:, protected], original.local_xyzw[:, protected])
                np.testing.assert_array_equal(sequence.root, original.root)
                np.testing.assert_array_equal(sequence.local_xyzw, original.local_xyzw)
                self.assertLess(metrics['head_displacement_m'].max(), .05+1e-6)
                self.assertLess(metrics['wrist_displacement_m'].max(), .02+1e-6)
                again, _, second = correct_sequence(replace(sequence, local_xyzw=output), profile)
                self.assertEqual(second['changed_frames'], 0)
                np.testing.assert_array_equal(output, again)

    def test_quaternion_sign_does_not_change_solution_or_violation(self):
        sequence, profile = example()
        first, metrics, _ = correct_sequence(sequence, profile)
        sequence.local_xyzw[::2] *= -1
        second, other, _ = correct_sequence(sequence, profile)
        np.testing.assert_allclose(metrics['joint_violation_after_deg'], other['joint_violation_after_deg'], atol=1e-6)
        np.testing.assert_allclose(abs(np.sum(first*second, axis=-1)), 1, atol=1e-8)

    def test_unreachable_repair_retains_source_with_diagnostics(self):
        sequence, profile = example(wrist_x=-100)
        output, metrics, report = correct_sequence(sequence, profile, replace(CorrectionSettings(), max_iterations=12))
        np.testing.assert_array_equal(output, sequence.local_xyzw)
        self.assertGreater(report['joint_limit_frames_after'], 0)
        self.assertFalse(any(w['accepted'] for w in report['windows']))
        self.assertTrue(np.isfinite(metrics['candidate_correction_rotvec']).all())

    def test_constraint_jacobian_is_finite_and_matches_finite_difference(self):
        import torch
        sequence, profile = example(frames=6)
        settings = CorrectionSettings()
        weight, cone, support, _ = attack_envelope(sequence, profile, settings, np.array([0, 1, 0]))
        problem = ArmProblem(sequence, profile, settings, weight, cone, support, [0, 1, 0], 'cpu')
        rng = np.random.default_rng(17)
        x = rng.normal(0, .003, (6, 3, 3))
        frames = np.arange(6)
        def f(z):
            value, constraints = problem.values(z, frames, z)
            return torch.cat((value[None], constraints))
        analytic = torch.autograd.functional.jacobian(f, problem.tensor(x), vectorize=True).numpy()
        self.assertTrue(np.isfinite(analytic).all())
        eps = 1e-6
        before, after = x.copy(), x.copy()
        before[2, 2, 0] -= eps
        after[2, 2, 0] += eps
        numeric = (f(problem.tensor(after))-f(problem.tensor(before))).numpy()/(2*eps)
        np.testing.assert_allclose(analytic[:, 2, 2, 0], numeric, atol=1e-5, rtol=1e-4)

    def test_two_hand_constraint_and_timing_modes(self):
        for overhead in (False, True):
            sequence, profile = example(frames=60, wrist_x=0)
            theta = 65*np.tanh((30-np.arange(60))/2.)
            sequence.local_xyzw[:, 20] = (Rotation.from_euler('y', theta, degrees=True) *
                                          Rotation.from_euler('z', -60 if overhead else 0, degrees=True)).as_quat()
            weight, cone, _, events = attack_envelope(sequence, profile, CorrectionSettings(), np.array([0, 1, 0]))
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]['kind'], 'overhead_like' if overhead else 'groundstroke_like')
            self.assertGreater(weight[30], .5)
            self.assertAlmostEqual(np.degrees(cone[30]), 60 if overhead else 45)
            self.assertEqual(weight[0], 0)
            self.assertEqual(weight[-1], 0)
        sequence, profile = example(frames=6, wrist_x=0)
        problem = ArmProblem(sequence, profile, CorrectionSettings(), np.ones(6), np.full(6, np.pi/4),
                             np.ones(6), [0, 1, 0], 'cpu')
        # A wrist change that moves the handle must violate support coupling.
        delta = np.zeros((6, 3, 3))
        delta[:, 2, 2] = .4
        geometry = problem.geometry(problem.tensor(delta), np.arange(6))
        anchor = geometry[1] + problem.rotate(geometry[2], problem.tensor(profile.shaft*.1))
        shift = problem.torch.linalg.vector_norm(problem.other-anchor-problem.base_support, dim=-1).numpy()
        self.assertGreater(shift.min(), CorrectionSettings().support_hand_change_m)
        _, constraints = problem.values(problem.tensor(delta), np.arange(6))
        self.assertTrue((constraints[-6:].numpy() < 0).all())

    def test_new_ground_penetration_is_rejected_by_collision_constraints(self):
        sequence, profile = example(frames=6, wrist_x=0)
        source_pos, _ = sequence.geometry()
        # Put the source's lowest racket sample 2 cm above the floor.
        sequence.root[:, 2] -= source_pos[:, 22, 2] - .20
        problem = ArmProblem(sequence, profile, CorrectionSettings(), np.zeros(6), np.full(6, np.pi/4),
                             np.zeros(6), [0, 1, 0], 'cpu')
        delta = np.zeros((6, 3, 3))
        delta[:, 2, 2] = np.pi/2
        geometry = problem.geometry(problem.tensor(delta), np.arange(6))
        clearance = problem.clearance(geometry, np.arange(6))
        threshold = problem.base_clearance.clamp_max(0)-CorrectionSettings().penetration_tolerance_m
        self.assertLess(float((clearance-threshold).min()), -.1)

    def test_edge_on_face_improves_and_window_seams_remain_bounded(self):
        sequence, profile = example(frames=30, wrist_x=0)
        sequence.local_xyzw[:, 0] = Rotation.from_euler('x', 45, degrees=True).as_quat()
        with patch('uhc.utils.racket_motion_correction.attack_envelope', return_value=(
                np.ones(30), np.full(30, np.pi/4), np.zeros(30), [])):
            output, arrays, report = correct_sequence(sequence, profile,
                                                      replace(CorrectionSettings(), max_iterations=60))
        self.assertGreater(report['changed_frames'], 0)
        self.assertLess(np.mean(arrays['face_angle_after_deg']), 70)
        d = arrays['correction_rotvec']
        dq = Rotation.from_rotvec(d.reshape(-1, 3)).as_quat().reshape(-1, 3, 4)
        velocity = (Rotation.from_quat(dq[:-1].reshape(-1, 4)).inv() *
                    Rotation.from_quat(dq[1:].reshape(-1, 4))).as_rotvec().reshape(-1, 3, 3)*sequence.fps
        self.assertLessEqual(np.degrees(np.linalg.norm(velocity, axis=-1)).max(), 600.02)
        acceleration = np.diff(velocity, axis=0)*sequence.fps
        self.assertLessEqual(np.degrees(np.linalg.norm(acceleration, axis=-1)).max(), 6000.2)

    def test_bad_settings_and_net_crossing_fail_explicitly(self):
        for kwargs in ({'window_frames': 3}, {'wrist_displacement_m': -1}, {'overhead_cone_deg': 90},
                       {'max_iterations': 3.0}):
            with self.assertRaises(ValueError):
                CorrectionSettings(**kwargs)
        sequence, profile = example()
        sequence.root[:, 1] = np.linspace(-1, 1, 18)
        with self.assertRaisesRegex(ValueError, 'side is ambiguous'):
            correct_sequence(sequence, profile)


class DiagnosticsTests(unittest.TestCase):
    def test_replot_needs_only_cached_metrics(self):
        from uhc.utils.correct_racket_motion import plot_metrics
        sequence, profile = example()
        _, arrays, report = correct_sequence(sequence, profile)
        report.update(sequence='test', effective_hand='right', interval_summary={})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            np.savez_compressed(root/'diagnostics.npz', **arrays)
            (root/'report.json').write_text(json.dumps(report))
            plot_metrics(root/'diagnostics.npz', root/'report.json', root/'metrics.png')
            self.assertGreater((root/'metrics.png').stat().st_size, 1000)


if __name__ == '__main__':
    unittest.main()
