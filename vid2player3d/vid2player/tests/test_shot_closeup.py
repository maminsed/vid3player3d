"""Shot replay timing, camera, attachment and display-free rendering coverage."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import imageio.v2 as imageio
import numpy as np
import torch

from vid2player.utils.shot_closeup import (
    ShotCloseupRenderer, fixed_camera, select_shot_frames, validate_render_device)


def samples(count=120, contact=59):
    result = []
    for i in range(count):
        body = np.zeros((1, 13), dtype=np.float32)
        body[:, 6] = 1
        pre, post = np.zeros(13, dtype=np.float32), np.zeros(13, dtype=np.float32)
        pre[6] = post[6] = 1
        pre[0], post[0] = (i - 60) / 60, (i + 1 - 60) / 60
        result.append(dict(control_step=i // 2 + 1, interval_in_control_step=i % 2,
                           time_start_s=i / 60, time_end_s=(i + 1) / 60,
                           pre_body_state=body.copy(), post_body_state=body.copy(),
                           pre_ball_state=pre, post_ball_state=post,
                           accepted_contact=i == contact))
    return result


class ShotCloseupTests(unittest.TestCase):
    center = dict(wrist_id=0, offset=np.zeros(3))

    def test_contact_window_preserves_all_boundaries_and_original_ids(self):
        frames, center, reason = select_shot_frames(samples(), 30, 1 / 30, self.center)
        self.assertEqual(reason, 'first_accepted_contact')
        self.assertEqual(center, 1.)
        self.assertEqual([f['physics_frame'] for f in frames], list(range(30, 91)))
        np.testing.assert_allclose(np.diff([f['time_s'] for f in frames]), 1 / 60)
        impact = frames[30]
        self.assertEqual((impact['control_step'], impact['physics_interval'], impact['boundary']), (30, 1, 'post'))
        self.assertAlmostEqual(len(frames) / 15, 4 * len(frames) / 60)

    def test_float32_simulator_dt_keeps_window_boundary_poses(self):
        recorded = samples()
        ratio = float(np.float32(1 / 60)) / (1 / 60)
        for sample in recorded:
            sample['time_start_s'] *= ratio
            sample['time_end_s'] *= ratio
        frames, _, _ = select_shot_frames(recorded, 30, 1 / 30, self.center)
        self.assertEqual([f['physics_frame'] for f in frames], list(range(30, 91)))

    def test_miss_uses_closest_approach_and_legacy_contact_uses_control_step(self):
        frames, center, reason = select_shot_frames(samples(contact=-1), None, 1 / 30, self.center)
        self.assertEqual(center, 1.)
        self.assertEqual(reason, 'closest_approach_no_contact')
        self.assertEqual(len(frames), 61)
        _, center, reason = select_shot_frames(samples(contact=-1), 15, 1 / 30, self.center)
        self.assertEqual((center, reason), (.5, 'first_contact_control_step'))

    def test_partial_empty_and_invalid_rollouts(self):
        frames, _, _ = select_shot_frames(samples(count=2, contact=0), 1, 1 / 30, self.center)
        self.assertEqual([f['physics_frame'] for f in frames], [0, 1, 2])
        self.assertEqual(frames[0]['boundary'], 'pre')
        self.assertEqual(select_shot_frames([], None, 1 / 30, self.center)[0], [])
        invalid = samples(count=2, contact=-1)
        invalid[-1]['post_body_state'][:] = np.nan
        frames, _, _ = select_shot_frames(invalid, None, 1 / 30, self.center)
        self.assertTrue(all(np.isfinite(f['body_state']).all() for f in frames))

    def test_hitting_side_and_handedness(self):
        points = np.array([[-1., -1., .6], [1., 1., 2.]])
        for hand in (True, False):
            for side in (-1, 1):
                camera = fixed_camera(points, [1., 0., 0.], np.array([side, 0., 1.]), np.zeros(3), hand)
                self.assertEqual(camera['side'], 'right' if side == 1 else 'left')
                self.assertEqual(camera['stroke'], 'forehand' if (side == 1) == hand else 'backhand')
                self.assertTrue(camera['fixed_in_world'])
                basis = np.array(camera['basis'])
                np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-6)
                np.testing.assert_allclose(basis[2], [-side, 0., 0.])
                np.testing.assert_allclose(basis[1], [0., 0., 1.])

    def test_sideline_direction_ignores_shoulder_turn_and_fits_feet(self):
        points = np.array([[0., -1., 0.], [0., 1., 2.], [.3, 0., 1.]])
        for right in ([1., 0., 0.], [.2, .9, .1], [-.6, .4, 0.]):
            camera = fixed_camera(points, right, np.array([1., 0., 1.]), np.zeros(3), True)
            basis = np.array(camera['basis'])
            np.testing.assert_allclose(basis[2], [-1., 0., 0.])
            projected = (points - camera['target']) @ basis.T / camera['half_height_m']
            self.assertLess(abs(projected[:, 1]).max(), 1.)
            self.assertLess(abs(projected[:, 0]).max(), 640 / 408)

    def test_explicit_cuda_never_falls_back(self):
        with patch('torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'requires CUDA'):
                validate_render_device('cuda:0')
        with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.device_count', return_value=1):
            with self.assertRaisesRegex(ValueError, 'unavailable CUDA device'):
                validate_render_device('cuda:10')
        with patch('pytorch3d.renderer.rasterize_meshes', side_effect=RuntimeError('rasterizer failed')):
            with self.assertRaisesRegex(RuntimeError, 'cannot run.*cpu'):
                validate_render_device('cpu')

    def test_cpu_rasterizer_attachment_and_encoded_video(self):
        import trimesh
        validate_render_device('cpu')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trimesh.creation.box(extents=[.1, .1, .1]).export(str(root/'body.stl'))
            asset = root/'player.xml'
            asset.write_text('''<mujoco><asset><mesh name="body" file="body.stl"/></asset>
<worldbody><body name="Pelvis"><geom type="mesh" mesh="body"/>
<body name="L_Ankle"><geom type="mesh" mesh="body"/></body>
<body name="R_Shoulder"><geom type="mesh" mesh="body"/></body>
<body name="L_Shoulder"><geom type="mesh" mesh="body"/></body>
<body name="R_Wrist"><geom type="mesh" mesh="body"/>
<body name="Racket" pos="0.5 0 0">
<geom type="cylinder" fromto="0 0 0 -0.35 0 0" size=".016"/>
<geom type="cylinder" fromto="0 -.015 0 0 .015 0" size=".15"/>
</body></body></body></worldbody></mujoco>''')
            names = ['Pelvis', 'R_Shoulder', 'L_Shoulder', 'R_Wrist', 'Racket', 'L_Ankle']
            renderer = ShotCloseupRenderer(asset, names, 'cpu', .033)
            self.assertTrue(renderer.fit_parts[renderer.body_ids == names.index('L_Ankle')].all())
            np.testing.assert_allclose(renderer.racket_center['offset'], [.5, 0, 0])
            self.assertEqual(renderer.racket_center['wrist_id'], 3)
            body = np.zeros((6, 13), dtype=np.float32)
            body[:, 6] = 1
            body[:, 2] = 1
            body[5, 2] = 0
            body[1, 0], body[2, 0] = .3, -.3
            body[3, 0] = .6
            # Racket raw coordinates are deliberately wrong. Rendering must use
            # the fixed XML attachment and the actual rotated wrist instead.
            body[4, :3] = 100
            body[3, 3:7] = [0, 0, 2 ** -.5, 2 ** -.5]
            sample = samples(count=1, contact=0)[0]
            sample['pre_body_state'] = sample['post_body_state'] = body
            sample['pre_ball_state'][:3] = sample['post_ball_state'][:3] = [1.1, .1, 1.]
            frames, _, _ = select_shot_frames([sample], 1, 1 / 30, renderer.racket_center)
            vertices = renderer.world_vertices(frames).numpy()
            self.assertLess(abs(vertices).max(), 3.)
            racket_mask = ((renderer.colors[:, 0] > .9) & (renderer.colors[:, 1] > .5)).cpu().numpy()
            head_faces = renderer.faces.cpu().numpy()[racket_mask]
            head = vertices[0, np.unique(head_faces)]
            np.testing.assert_allclose(head.mean(0), [.6, .5, 1.], atol=1e-6)
            # +Y in the racket frame becomes -X after this wrist rotation.
            # Check both visible caps and both reward selections, including the
            # unclassified case, against actual rasterized pixels.
            for visible_sign in (-1, 1):
                camera = dict(target=[.6, .5, 1.], half_height_m=.25,
                              basis=[[0, -visible_sign, 0], [0, 0, 1], [visible_sign, 0, 0]])
                for selected_sign in (-1, 0, 1):
                    pixels = renderer.render_batch(frames[:1], camera, selected_sign)[0].astype(float)
                    cyan = (pixels[..., 1] > 2 * pixels[..., 0]) & (pixels[..., 2] > 2 * pixels[..., 0])
                    # Sample above the handle where neither cap is occluded.
                    self.assertEqual(bool(cyan[140, 320]), selected_sign == visible_sign,
                                     (visible_sign, selected_sign, pixels[140, 320].tolist()))
            output = root/'shot_closeup.mp4'
            metadata = renderer.export(output, [sample], 1, 1 / 30, 1 / 60, True, 1,
                                       orientation_face_sign=1)
            self.assertEqual(metadata['frame_count'], 2)
            self.assertEqual(metadata['orientation_face_sign'], 1)
            self.assertEqual(metadata['fps'], 15)
            with imageio.get_reader(str(output)) as reader:
                images = list(reader.iter_data())
                self.assertEqual(len(images), 2)
                self.assertEqual(images[0].shape, (480, 640, 3))
                self.assertAlmostEqual(reader.get_meta_data()['fps'], 15)
                self.assertGreater(images[0][:69].std(), 5)
                self.assertGreater(images[0][72:].std(), 5)


if __name__ == '__main__':
    unittest.main()
