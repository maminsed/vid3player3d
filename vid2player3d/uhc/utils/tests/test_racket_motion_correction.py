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
    BODY_NAMES, BODY_PARENTS, CorrectionSettings, MotionSequence,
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

    def test_large_wrist_violation_is_repaired_without_alignment(self):
        sequence, profile = example(wrist_x=-100)
        output, metrics, report = correct_sequence(sequence, profile)
        self.assertEqual(report['wrist_limit_frames_after'], 0)
        self.assertEqual(report['alignment_changed_frames'], 0)
        np.testing.assert_array_equal(output[:, 21], sequence.local_xyzw[:, 21])

    def test_selective_roll_and_path_limits(self):
        sequence, profile = example(frames=60, wrist_x=0)
        # Source face is 35 degrees from net: a small roll can reach 25.
        sequence.local_xyzw[:, 0] = Rotation.from_euler('x', -10, degrees=True).as_quat()
        events = [dict(attack_frame=30, kind='groundstroke_like', weight=1.)]
        envelope = (np.ones(60), np.full(60, np.radians(25)), np.zeros(60, bool), events)
        with patch('uhc.utils.racket_motion_correction.attack_envelope', return_value=envelope):
            output, metrics, report = correct_sequence(sequence, profile)
        self.assertGreater(report['alignment_changed_frames'], 0)
        self.assertLessEqual(metrics['face_angle_after_deg'][30], 25.0001)
        self.assertLessEqual(metrics['head_displacement_m'].max(), .100001)
        self.assertLessEqual(abs(metrics['forearm_roll_deg']).max(), 45)
        p0, _ = sequence.geometry()
        p1, _ = sequence.geometry(output)
        np.testing.assert_allclose(p0[:, :23], p1[:, :23], atol=1e-12)
        np.testing.assert_array_equal(output[:15], sequence.local_xyzw[:15])
        for kind, confidence, budget in [('overhead_like', 1., .1), ('groundstroke_like', .5, .1),
                                          ('groundstroke_like', 1., .00001)]:
            events[0].update(kind=kind, weight=confidence)
            with patch('uhc.utils.racket_motion_correction.attack_envelope', return_value=envelope):
                unchanged, _, rejected = correct_sequence(sequence, profile, replace(CorrectionSettings(), head_displacement_m=budget))
            self.assertEqual(rejected['alignment_changed_frames'], 0)
            np.testing.assert_array_equal(unchanged, sequence.local_xyzw)

    def test_collision_and_support_rejection_preserve_wrist_repair(self):
        sequence, profile = example(frames=60, wrist_x=-25)
        sequence.local_xyzw[:, 0] = Rotation.from_euler('x', -10, degrees=True).as_quat()
        events = [dict(attack_frame=30, kind='groundstroke_like', weight=1.)]
        envelope = (np.ones(60), np.full(60, np.radians(25)), np.ones(60, bool), events)
        with patch('uhc.utils.racket_motion_correction.attack_envelope', return_value=envelope):
            output, _, report = correct_sequence(sequence, profile, replace(CorrectionSettings(), support_hand_change_m=1e-8))
        self.assertEqual(report['alignment_changed_frames'], 0)
        self.assertEqual(report['wrist_limit_frames_after'], 0)
        envelope = (envelope[0], envelope[1], np.zeros(60, bool), events)
        calls = []
        def blocked(*args):
            calls.append(1)
            return np.full((60, 31, 3), 0. if len(calls) == 1 else -1.)
        with patch('uhc.utils.racket_motion_correction.attack_envelope', return_value=envelope), patch(
                'uhc.utils.racket_motion_correction.racket_clearance', side_effect=blocked):
            output, _, report = correct_sequence(sequence, profile)
        self.assertEqual(report['alignment_changed_frames'], 0)
        self.assertEqual(report['wrist_limit_frames_after'], 0)

    def test_bad_settings_and_net_crossing_fail_explicitly(self):
        for kwargs in ({'head_displacement_m': -1}, {'event_confidence': 2}, {'roll_step_deg': 100}):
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
