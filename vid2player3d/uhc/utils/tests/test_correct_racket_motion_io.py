"""Actual MotionLib consumer and CLI tests; run in the vid2player3d environment."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

from isaacgym import gymapi  # noqa: F401; must precede torch
import numpy as np
import torch
import yaml

from embodied_pose.utils.motion_lib import MotionLib
from uhc.utils.correct_racket_motion import main
from uhc.utils.tests.test_racket_motion_correction import example
from poselib.poselib.skeleton.skeleton3d import SkeletonTree, SkeletonState, SkeletonMotion


class MotionLibIOTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root/'clip'
        self.source.mkdir()
        sequence, _ = example()
        tree = SkeletonTree(list(sequence.joint_names), torch.tensor(sequence.parents, dtype=torch.int32),
                            torch.tensor(sequence.offsets, dtype=torch.float32))
        state = SkeletonState.from_rotation_and_root_translation(
            tree, torch.tensor(sequence.local_xyzw, dtype=torch.float32),
            torch.tensor(sequence.root, dtype=torch.float32), is_local=True)
        data = SkeletonMotion.from_skeleton_state(state, fps=30).to_dict()
        data.update(seq_name='clip', seq_idx=7, beta=np.zeros(10), beta_idx=0, gender='neutral',
                    body_scale=1., min_verts_h=0., pose_aa=np.zeros((18, 72)))
        self.motion = MotionLib({'clip': data}, list(range(1, 24)), list(range(0, 70, 3)),
                                [3, 7, 18, 23], device='cpu', clean_up=True)
        self.motion._motion_handedness = [dict(handedness='right', status='detected',
                                              reason='test', agreement=1., report_path=None)]
        self.part = self.source/'mlib_part_00000.pth'
        torch.save(self.motion, self.part)
        self.original_bytes = self.part.read_bytes()
        (self.source/'args.yml').write_text(yaml.safe_dump(dict(sequence_name='clip', frame_count=18,
            fps=30., xy_enabled=True, coordinate_system=dict(z='up', y='toward far baseline', units='meters'))))
        (self.source/'shape_data.pkl').write_bytes(b'unchanged companion metadata')
        (self.source/'seq_name_splits.pkl').write_bytes(b'sequence split metadata')
        for filename in ('source.mp4', 'source.jpg', 'correction_diagnostics.pkl', 'arbitrary.txt'):
            (self.source/filename).write_bytes(b'not a low-level companion')
        for folder in ('images', 'videos', 'handedness'):
            (self.source/folder).mkdir()
            (self.source/folder/'unused.bin').write_bytes(b'do not copy')

    def run_cli(self, *extra):
        return main(['--video', str(self.source), '--out-dir', str(self.root/'out'), *extra])

    def test_real_class_shapes_sampling_metadata_and_source_preserved(self):
        destination = self.run_cli()
        result = torch.load(destination/self.part.name, map_location='cpu', weights_only=False)
        self.assertEqual(destination, self.root/'out/clip')
        self.assertIs(type(result), type(self.motion))
        for key, value in vars(self.motion).items():
            if isinstance(value, torch.Tensor):
                self.assertEqual(value.shape, getattr(result, key).shape)
                self.assertEqual(value.dtype, getattr(result, key).dtype)
        for key in ('_motion_bodies', '_motion_min_verts_h', 'grvs', 'gravs', '_motion_weights'):
            torch.testing.assert_close(getattr(self.motion, key), getattr(result, key), rtol=0, atol=0)
        self.assertEqual(result._motion_seq_ids.tolist(), [7])
        self.assertEqual((destination/'shape_data.pkl').read_bytes(), b'unchanged companion metadata')
        self.assertEqual(self.part.read_bytes(), self.original_bytes)
        report = json.loads((destination/'report.json').read_text())
        self.assertEqual(report['joint_limit_frames_after'], 0)
        self.assertEqual(report['changed_frames'], 18)
        with np.load(destination/'diagnostics.npz') as diagnostics:
            self.assertGreater(len(diagnostics['window_candidate_with_context']), 0)
        self.assertTrue((destination/'metrics.png').is_file())
        self.assertEqual({p.name for p in destination.iterdir()}, {
            self.part.name, 'args.yml', 'shape_data.pkl', 'seq_name_splits.pkl',
            'metrics.png', 'diagnostics.npz', 'report.json'})
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.run_cli()

    def test_unknown_is_byte_identical_and_override_is_explicit(self):
        from embodied_pose.utils.handedness import compact_record
        self.motion._motion_handedness = [compact_record()]
        torch.save(self.motion, self.part)
        source_bytes = self.part.read_bytes()
        destination = self.run_cli()
        self.assertEqual((destination/self.part.name).read_bytes(), source_bytes)
        override = main(['--video', str(self.source), '--out-dir', str(self.root/'override'),
                         '--unknown-hand', 'right'])
        result = torch.load(override/self.part.name, map_location='cpu', weights_only=False)
        self.assertEqual(result._motion_handedness[0]['status'], 'overridden')
        self.assertEqual(result._motion_handedness[0]['handedness'], 'right')
        report = json.loads((override/'report.json').read_text())
        self.assertEqual(report['original_handedness']['handedness'], 'unknown')

    def test_sidecar_hand_is_embedded_without_copying_report(self):
        del self.motion._motion_handedness
        torch.save(self.motion, self.part)
        sidecar = self.source/'handedness/handedness.json'
        sidecar.write_text(json.dumps(dict(sequence='clip', handedness='right')))
        # Default execution must not import or initialize the preview renderer.
        with patch.dict(sys.modules, {'uhc.utils.racket_motion_video': None}):
            destination = self.run_cli()
        result = torch.load(destination/self.part.name, map_location='cpu', weights_only=False)
        self.assertEqual(result._motion_handedness[0]['handedness'], 'right')
        self.assertFalse((destination/'handedness').exists())
        self.assertFalse((destination/'handedness.json').exists())
        from embodied_pose.utils.handedness import attach_metadata
        sidecar.write_text(json.dumps(dict(sequence='clip', handedness='left')))
        self.assertEqual(attach_metadata(result, self.part)[0]['handedness'], 'right')
        result._motion_handedness[0]['handedness'] = 'unknown'
        self.assertEqual(attach_metadata(result, self.part)[0]['handedness'], 'unknown')

    def test_unknown_without_embedded_record_adds_metadata_only(self):
        del self.motion._motion_handedness
        torch.save(self.motion, self.part)
        destination = self.run_cli()
        result = torch.load(destination/self.part.name, map_location='cpu', weights_only=False)
        self.assertEqual(result._motion_handedness[0]['handedness'], 'unknown')
        for key, value in vars(self.motion).items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, getattr(result, key), rtol=0, atol=0)

    def test_encoder_failure_retains_diagnostics(self):
        with patch('uhc.utils.racket_motion_video.write_comparison_video', side_effect=RuntimeError('encoder unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'cached diagnostics'):
                self.run_cli('--audit-only', '--verbose')
        failure = self.root/'out/clip.failed'
        self.assertTrue((failure/'diagnostics.npz').is_file())
        self.assertFalse((self.root/'out/clip').exists())
        self.assertEqual(json.loads((failure/'report.json').read_text())['error'], 'encoder unavailable')

    def test_verbose_renders_decodable_root_anchored_video(self):
        import imageio.v2 as imageio
        from uhc.utils.racket_motion_video import RacketComparisonVideo
        vertices = RacketComparisonVideo._vertices
        roots = []

        def capture(video, model, pose, beta, root, scale=1.):
            roots.append(root.copy())
            return vertices(video, model, pose, beta, root, scale)

        with patch.object(RacketComparisonVideo, '_vertices', capture):
            destination = self.run_cli('--audit-only', '--verbose')
        self.assertTrue(roots)
        for root in roots:
            np.testing.assert_array_equal(root, np.zeros_like(root))
        with imageio.get_reader(destination/'comparison.mp4') as reader:
            self.assertEqual(reader.get_meta_data()['fps'], 30.)
            frames = list(reader.iter_data())
        self.assertEqual(len(frames), 18)
        self.assertEqual(frames[0].shape, (600, 960, 3))
        for start in (0, 200, 400):
            self.assertGreater(frames[0][start+30:start+190, 650:950].std(), 5.)
        report = json.loads((destination/'report.json').read_text())
        self.assertEqual(report['video']['fps'], 30.)
        self.assertEqual(report['video']['source_frame_indices'], list(range(18)))

    def test_player_cameras_stay_fixed_during_arm_and_root_motion(self):
        from scipy.spatial.transform import Rotation
        from uhc.utils.racket_motion_video import RacketComparisonVideo, write_comparison_video
        sequence, profile = example(frames=6)
        elbow = sequence.joint_names.index(profile.joints[1])
        sequence.local_xyzw[:, elbow] = Rotation.from_euler(
            'z', np.linspace(-40, 40, 6), degrees=True).as_quat()
        sequence.root[:, 2] += np.linspace(0, .4, 6)
        observed = {}
        panel = RacketComparisonVideo.panel

        def capture(video, src, dst, faces, joints, rackets, camera, size, title, arm_ids):
            observed.setdefault(title, []).append(camera[1](np.zeros((1, 3))))
            return panel(video, src, dst, faces, joints, rackets, camera, size, title, arm_ids)

        with patch.object(RacketComparisonVideo, 'panel', capture):
            report = write_comparison_video(self.root/'fixed_views.mp4', self.motion,
                                            sequence, sequence.local_xyzw, profile)
        for label in ('Player front', 'Player right', 'Player left'):
            roots = observed[label]
            self.assertEqual(len(roots), 6)
            for root in roots[1:]:
                np.testing.assert_array_equal(root, roots[0])
        self.assertTrue(report['inset_camera_height_fixed'])
        self.assertTrue(np.isfinite(report['inset_camera_height_root_m']))

    def test_audit_only_writes_no_motion(self):
        destination = self.run_cli('--audit-only')
        self.assertFalse(list(destination.glob('*.pth')))
        self.assertTrue((destination/'metrics.png').is_file())
        self.assertEqual(json.loads((destination/'report.json').read_text())['status'], 'audit_only')

    def test_output_failure_retains_solver_cache_without_partial_library(self):
        with patch('uhc.utils.correct_racket_motion.write_motion_folder', side_effect=ValueError('synthetic save failure')):
            with self.assertRaisesRegex(RuntimeError, 'cached diagnostics'):
                self.run_cli()
        failure = self.root/'out/clip.failed'
        self.assertTrue((failure/'diagnostics.npz').is_file())
        self.assertTrue((failure/'metrics.png').is_file())
        self.assertFalse(list(failure.glob('*.pth')))
        self.assertEqual(json.loads((failure/'report.json').read_text())['error'], 'synthetic save failure')


if __name__ == '__main__':
    unittest.main()
