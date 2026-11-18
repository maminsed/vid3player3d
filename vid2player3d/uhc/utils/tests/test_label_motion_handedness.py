"""CPU tests for ambiguous grips, anatomical symmetry, and evidence fusion."""
import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from vid2player3d.uhc.utils.label_motion_handedness import (
    mask_observation, motion_features, stroke_events, decide, resolve_inputs, shadow_candidates,
    debug_frame_status, debug_event_status, render_debug_video,
    visual_sample_frames, racket_tracks, extension_phase,
)


class HandednessTests(unittest.TestCase):
    def test_shadow_filter_preserves_low_rackets_and_uncertain_feet(self):
        upper = np.array([[40, 20], [60, 20], [60, 40], [40, 40]])
        lower = upper + [0, 65]
        pose = np.zeros((17, 3))
        pose[[9, 10]] = [[50, 30, 1], [90, 30, 1]]
        pose[[15, 16]] = [[50, 100, 1], [80, 100, 1]]
        np.testing.assert_array_equal(shadow_candidates([upper, lower], pose, 100), [False, True])
        pose[[15, 16], 2] = .1
        self.assertFalse(shadow_candidates([upper, lower], pose, 100).any())
        pose[[15, 16], 2] = 1
        pose[9, :2] = [50, 90]  # A real low racket near a wrist must survive.
        self.assertFalse(shadow_candidates([upper, lower], pose, 100).any())
        self.assertFalse(shadow_candidates([lower], pose, 100).any())
        upper = np.array([[40, 65], [60, 65], [60, 75], [40, 75]])
        lower = upper + [0, 20]
        pose[9, :2] = [50, 74]
        self.assertIsNone(mask_observation([upper, lower], [.8, .7], pose[[9, 10], :2], 100))
        dropped = shadow_candidates([upper, lower], pose, 100)
        np.testing.assert_array_equal(dropped, [False, True])
        observation = mask_observation([upper], [.8], pose[[9, 10], :2], 100)
        self.assertEqual(observation['hand'], 0)

    def test_one_visual_vote_can_outweigh_opposite_half_geometry_vote(self):
        events, arrays, pose = self.fixtures()
        events.append(dict(events[0], start=15, end=30, peak=22, hand=1, kind='serve_like'))
        arrays['visual_hand'] = np.r_[np.zeros(15), np.full(15, -1)]
        arrays['racket_detection_confidence'] = np.full(30, .8)
        result = decide(copy.deepcopy(events), arrays, np.ones((30, 17, 3)), 30)
        self.assertEqual(result['handedness'], 'left')
        self.assertAlmostEqual(result['agreement'], 2/3)
        events[1]['hand'] = 0
        result = decide(events, arrays, np.ones((30, 17, 3)), 30)
        self.assertEqual(result['handedness'], 'left')
        self.assertEqual(result['agreement'], 1.)

    def test_batch_runner_skips_existing_outputs_from_its_working_directory(self):
        import os
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root/'data/motion_lib_4'/'clip with spaces'/'handedness'
            output.mkdir(parents=True)
            (output/'handedness.json').write_text('{"handedness":"left"}')
            for name in ('diagnostics.npz', 'metrics.png'):
                (output/name).write_bytes(b'nonempty')
            script = Path(__file__).resolve().parents[3]/'extraction_pipeline_label_handedness.sh'
            shutil.copyfile(script, root/script.name)
            (root/'logs').mkdir()
            result = subprocess.run(['bash', str(root/script.name)], cwd=root, env=os.environ,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            log = (root/'logs/mylogs.txt').read_text()
            self.assertIn('already complete', log)
            self.assertEqual((root/'logs/pythonlogs.txt').read_text(), '')

    @staticmethod
    def phase_features(hand=1, overhead=False, toss=False):
        """An accelerating outward swing, with the other wrist withdrawing."""
        n, fps = 100, 30
        frames = np.arange(n)
        pulse = np.exp(-((frames-45)/4.)**2)
        velocity = np.zeros((n, 2, 3))
        velocity[:, hand, 1] = 15*pulse
        velocity[:, 1-hand, 1] = -7*pulse
        pelvis = np.cumsum(velocity, axis=0)/fps
        pelvis[:, 0, 0] = -1
        pelvis[:, 1, 0] = 1
        step = 1/(1+np.exp(-(frames-43)))
        elbow = np.full((n, 2), 90.)
        elbow[:, hand] += 65*step
        elbow[:, 1-hand] -= 25*step
        reach = np.ones((n, 2))
        reach[:, hand] += .5*step
        head = np.full((n, 2), -1.)
        if overhead:
            head[:, hand] += 2.4*np.exp(-((frames-44)/5.)**2)
        if toss:
            head[:, 1-hand] += 2.4*np.exp(-((frames-30)/6.)**2)
        return dict(court_aligned=np.array(True), wrist_speed_torso_s=np.linalg.norm(velocity, axis=-1),
                    wrist_velocity_pelvis=velocity, wrists_pelvis=pelvis, wrists_torso=pelvis.copy(),
                    wrist_height_above_head_torso=head, elbow_angle_degrees=elbow,
                    arm_reach_torso=reach, wrist_separation_shoulders=np.full(n, 2.),
                    wrist_separation_torso=np.full(n, 2.), arm_velocity_cosine=np.full(n, -1.))

    def test_overhead_without_toss_can_decide_and_toss_only_adds_support(self):
        for hand in (0, 1):
            for toss in (False, True):
                features = self.phase_features(hand, overhead=True, toss=toss)
                events = stroke_events(features, 30)
                arrays = dict(visual_hand=np.full(100, -1), racket_detection_confidence=np.full(100, np.nan))
                # Missing 2D wrists must not veto independent 3D evidence.
                result = decide(events, arrays, np.zeros((100, 17, 3)), 30)
                self.assertEqual(result['handedness'], ['left', 'right'][hand])
                accepted = [e for e in events if e['hand'] == hand]
                self.assertTrue(any(e['strong_overhead'] for e in accepted))
                self.assertEqual(any(e['toss_support'][hand] for e in accepted), toss)

    def test_geometry_groundstrokes_need_separate_events_and_reject_carrying(self):
        features = self.phase_features()
        events = stroke_events(features, 30)
        arrays = dict(visual_hand=np.full(100, -1), racket_detection_confidence=np.full(100, np.nan))
        self.assertEqual(decide(copy.deepcopy(events), arrays, np.zeros((100, 17, 3)), 30)['handedness'], 'right')
        # A weaker forward burst still needs repetition.
        features['wrist_velocity_pelvis'] *= .6
        features['wrist_speed_torso_s'] *= .6
        features['wrists_pelvis'][..., 1] *= .6
        features['wrists_torso'][..., 1] *= .6
        events = stroke_events(features, 30)
        self.assertEqual(decide(copy.deepcopy(events), arrays, np.zeros((100, 17, 3)), 30)['handedness'], 'unknown')
        doubled = {key: np.concatenate([value, value], axis=0) if value.ndim else value
                   for key, value in features.items()}
        events = stroke_events(doubled, 30)
        arrays = dict(visual_hand=np.full(200, -1), racket_detection_confidence=np.full(200, np.nan))
        self.assertEqual(decide(events, arrays, np.zeros((200, 17, 3)), 30)['handedness'], 'right')
        features['wrist_velocity_pelvis'][..., 1] = 0  # Fast arm motion, no forward swing.
        events = stroke_events(features, 30)
        arrays = dict(visual_hand=np.zeros(100), racket_detection_confidence=np.ones(100))
        result = decide(events, arrays, np.ones((100, 17, 3)), 30)
        self.assertEqual(result['handedness'], 'unknown')
        self.assertTrue(all(e['vote_weight'] == 0 for e in events))

    def test_court_twohanded_movement_does_not_choose_the_faster_hand(self):
        features = self.phase_features()
        features['wrist_separation_shoulders'][:] = .6
        features['arm_velocity_cosine'][:] = .95
        events = stroke_events(features, 30)
        self.assertTrue(events)
        self.assertTrue(all(e['hand'] == -1 for e in events))

    def test_faster_withdrawing_arm_cannot_win_a_court_stroke(self):
        features = self.phase_features()
        features['wrist_velocity_pelvis'][:, 0, 1] *= 4
        features['wrist_speed_torso_s'][:, 0] *= 4
        features['wrists_pelvis'][:, 0, 1] *= 4
        features['wrists_torso'][:, 0, 1] *= 4
        events = stroke_events(features, 30)
        arrays = dict(visual_hand=np.full(100, -1), racket_detection_confidence=np.full(100, np.nan))
        result = decide(events, arrays, np.zeros((100, 17, 3)), 30)
        self.assertEqual(result['handedness'], 'right')
        self.assertTrue(all(e['hand'] != 0 for e in events))

    def test_extension_can_finish_before_forward_speed_peaks(self):
        features = self.phase_features()
        frames = np.arange(100)
        # The elbow/reach peak before the forward velocity peak at frame 45.
        elbow = np.interp(frames, [0, 34, 39, 45, 50, 99], [100, 100, 165, 150, 90, 90])
        reach = np.interp(frames, [0, 34, 38, 45, 50, 99], [1., 1., 1.4, 1.1, 1., 1.])
        features['elbow_angle_degrees'][:, 1] = elbow
        features['arm_reach_torso'][:, 1] = reach
        events = stroke_events(features, 30)
        event = next(e for e in events if e['hand'] == 1)
        self.assertTrue(event['strong_groundstroke'])
        metric = event['phase_metrics'][1]
        self.assertLess(metric['extension_peak_frame'], event['attack_frames'][1])
        self.assertGreater(metric['elbow_extension'], 35.)
        self.assertGreater(metric['reach_change'], .2)
        self.assertLess(metric['elbow_change_at_attack'], 0.)
        self.assertLessEqual(metric['extension_start_frame'], metric['reach_peak_frame'])
        self.assertLessEqual(metric['reach_peak_frame'], metric['extension_peak_frame'])

    def test_past_extension_does_not_qualify_a_folded_recovery(self):
        features = self.phase_features()
        frames = np.arange(100)
        features['elbow_angle_degrees'][:, 1] = np.interp(
            frames, [0, 34, 40, 45, 99], [90, 90, 160, 110, 110])
        features['arm_reach_torso'][:, 1] = np.interp(
            frames, [0, 34, 40, 45, 99], [1., 1., 1.5, 1.1, 1.1])
        events = stroke_events(features, 30)
        self.assertTrue(all(e['hand'] == -1 for e in events))
        self.assertTrue(any('arm already folded after extension phase' in reasons
                            for e in events for reasons in e['geometry_rejections']))

    def test_extension_measurements_respect_order_bounds_and_frame_rate(self):
        for fps in (30, 60):
            time = np.arange(2*fps)/fps
            elbow = np.interp(time, [0, .6, .8, 1., 1.2, 2.], [100, 100, 160, 150, 90, 90])
            reach = np.interp(time, [0, .6, .8, 1., 1.2, 2.], [1., 1., 1.4, 1.1, 1., 1.])
            phase = extension_phase(elbow, reach, 0, fps, 2*fps, fps)
            self.assertAlmostEqual(phase['elbow_extension'], 60.)
            self.assertAlmostEqual(phase['reach_change'], .4)
            self.assertAlmostEqual(phase['elbow_recovery_degrees'], 10.)
            # A previous event's opening cannot leak across the event boundary.
            bounded = extension_phase(elbow, reach, round(.9*fps), fps, 2*fps, fps)
            self.assertAlmostEqual(bounded['elbow_extension'], 0.)
        # A large earlier reach followed by extension is not an outward reach.
        phase = extension_phase(np.array([90., 110., 130., 150.]),
                                np.array([2., 1.8, 1.6, 1.4]), 0, 3, 4, 30)
        self.assertEqual(phase['reach_change'], 0.)
        rising = extension_phase(np.array([90., 100., 120., 150.]),
                                 np.array([1., 1.1, 1.2, 1.4]), 0, 1, 4, 30)
        self.assertEqual(rising['elbow_recovery_degrees'], 0.)

    def test_dense_sampling_is_complete_unique_and_bounded(self):
        frames = visual_sample_frames(100, [dict(peak=0), dict(peak=45), dict(peak=99)], 30, 3)
        self.assertEqual(len(frames), len(set(frames)))
        self.assertEqual(frames[0], 0)
        self.assertEqual(frames[-1], 99)
        self.assertTrue(set(range(27, 64)).issubset(frames))
        self.assertTrue(set(range(0, 100, 3)).issubset(frames))

    def test_fixed_court_features_retain_motion_from_turning_shoulders(self):
        positions = np.zeros((90, 24, 3))
        positions[:, 11, 2] = .5
        for joint, x in [(15, -.2), (20, .2), (17, -.6), (22, .6)]:
            positions[:, joint] = [x, 0, .6]
        yaw = np.arange(90)/30
        x = positions[..., 0].copy()
        positions[..., 0] = x*np.cos(yaw[:, None])
        positions[..., 1] = x*np.sin(yaw[:, None])
        features = motion_features(positions, 30, court_aligned=True)
        self.assertLess(features['wrist_speed_torso_s'].max(), .05)
        self.assertGreater(np.linalg.norm(features['wrist_velocity_pelvis'], axis=-1).max(), 1.)

    def test_racket_tracks_keep_handoffs_but_do_not_fill_missing_frames(self):
        boxes = np.tile([0, 0, 100, 100], (12, 1))
        masks = np.full((12, 4), np.nan)
        masks[[0, 3, 6, 11]] = [[10, 10, 20, 20], [15, 10, 25, 20],
                                [20, 10, 30, 20], [95, 95, 100, 100]]
        ids = racket_tracks(dict(racket_box_video_pixels=masks), boxes, 30)
        self.assertEqual(ids[0], ids[6])
        self.assertNotEqual(ids[6], ids[11])
        self.assertTrue((ids[[1, 2, 4, 5]] == -1).all())

    def test_mask_requires_unique_separated_hand_and_target(self):
        polygon = np.array([[0, 0], [10, 0], [10, 30], [0, 30]])
        left = mask_observation([polygon], [.8], np.array([[5, 15], [80, 15]]), 100)
        self.assertEqual(left['hand'], 0)
        both = mask_observation([polygon], [.8], np.array([[4, 10], [6, 20]]), 100)
        self.assertEqual(both['hand'], -1)
        self.assertEqual(both['nearby_hand_count'], 2)
        self.assertIsNone(mask_observation([polygon, polygon], [.8, .7],
                                          np.array([[5, 15], [80, 15]]), 100))
        self.assertIsNone(mask_observation([polygon], [.8],
                                          np.array([[60, 15], [80, 15]]), 100))

    def test_body_coordinates_invariant_to_translation_scale_and_yaw(self):
        p = np.zeros((30, 24, 3))
        p[:, 11, 2] = .5
        p[:, 15] = [-.2, 0, .6]
        p[:, 20] = [.2, 0, .6]
        p[:, 16] = [-.4, 0, .6]
        p[:, 21] = [.4, 0, .6]
        p[:, 17] = [-.6, 0, .6]
        p[:, 22] = [.6, 0, .6]
        p[:, 17, 1] = np.sin(np.arange(30)/8)*.3
        original = motion_features(p, 30)
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        changed = motion_features(1.5*p @ rotation.T + [10, 20, 3], 30)
        for key in ('wrists_torso', 'wrist_speed_torso_s', 'elbow_angle_degrees'):
            np.testing.assert_allclose(original[key], changed[key], atol=1e-8)

    def fixtures(self, geometry=0, visual=0):
        events = [dict(start=0, end=15, peak=7, kind='groundstroke_like',
                       hand=geometry, score_ratio=3.)]
        arrays = dict(visual_hand=np.full(15, visual),
                      racket_detection_confidence=np.full(15, .8))
        pose = np.ones((15, 17, 3))
        return events, arrays, pose

    def test_agreement_accepts_and_conflict_abstains(self):
        events, arrays, pose = self.fixtures()
        self.assertEqual(decide(events, arrays, pose, 30)['handedness'], 'left')
        events, arrays, pose = self.fixtures(geometry=1)
        events[0]['kind'] = 'serve_like'
        self.assertEqual(decide(events, arrays, pose, 30)['reason'], 'conflicting_evidence')

    def test_no_visual_groundstroke_or_twohanded_evidence_stays_unknown(self):
        events, arrays, pose = self.fixtures(visual=-1)
        self.assertEqual(decide(events, arrays, pose, 30)['handedness'], 'unknown')
        events, arrays, pose = self.fixtures(geometry=-1, visual=-1)
        self.assertEqual(decide(events, arrays, pose, 30)['handedness'], 'unknown')
        self.assertEqual(decide([], arrays, pose, 30)['handedness'], 'unknown')

    def test_swapping_anatomical_evidence_flips_label(self):
        for hand, expected in [(0, 'left'), (1, 'right')]:
            events, arrays, pose = self.fixtures(geometry=hand, visual=hand)
            self.assertEqual(decide(events, arrays, pose, 30)['handedness'], expected)

    def test_faster_nonracket_arm_does_not_veto_a_visible_active_racket_hand(self):
        events, arrays, pose = self.fixtures(geometry=1, visual=0)
        events[0].update(geometry_scores=[3., 9.], excursion=[1., 2.], separated_fraction=1.)
        result = decide(events, arrays, pose, 30)
        self.assertEqual(result['handedness'], 'left')
        self.assertTrue(events[0]['geometry_corroborates_visual'])

    def test_opposite_visual_strokes_stay_unknown(self):
        events, arrays, pose = self.fixtures()
        events.append(dict(events[0], start=15, end=30, peak=22, hand=1))
        arrays['visual_hand'] = np.r_[np.zeros(15), np.ones(15)]
        arrays['racket_detection_confidence'] = np.full(30, .8)
        result = decide(events, arrays, np.ones((30, 17, 3)), 30)
        self.assertEqual(result['handedness'], 'unknown')
        self.assertEqual(result['reason'], 'conflicting_evidence')

    def test_serve_geometry_needs_multiple_events_and_reliable_pose(self):
        events, arrays, pose = self.fixtures(visual=-1)
        events[0]['kind'] = 'serve_like'
        self.assertEqual(decide(copy.deepcopy(events), arrays, pose, 30)['handedness'], 'unknown')
        events.append(dict(events[0], start=15, end=30, peak=22))
        arrays = {k: np.tile(v, 2) for k, v in arrays.items()}
        pose = np.ones((30, 17, 3))
        self.assertEqual(decide(copy.deepcopy(events), arrays, pose, 30)['handedness'], 'left')
        pose[..., 2] = .1
        self.assertEqual(decide(events, arrays, pose, 30)['handedness'], 'unknown')

    def test_twohanded_motion_does_not_vote_from_geometry(self):
        t = np.arange(90)/30
        trajectory = np.sin(t*8)
        features = dict(wrists_torso=np.stack([np.c_[trajectory, t*0, t*0]]*2, axis=1),
                        wrist_speed_torso_s=np.stack([abs(8*np.cos(t*8))]*2, axis=1),
                        wrist_separation_torso=np.full(90, .1))
        events = stroke_events(features, 30)
        self.assertTrue(events)
        self.assertTrue(all(e['hand'] == -1 for e in events))
        self.assertTrue(all(a['end'] <= b['start'] for a, b in zip(events, events[1:])))

    def test_alignment_uses_highres_global_frames_and_never_needs_rendered_videos(self):
        import cv2
        import torch
        import yaml
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            motion, tp, gv = root/'clip', root/'tp', root/'gv'/'clip'
            highres = root/'highres'
            motion.mkdir()
            tp.mkdir()
            highres.mkdir()
            (gv/'preprocess').mkdir(parents=True)
            source = dict(start_frame=100, end_frame=106, fps=30.)
            (gv/'0_input_video.json').write_text(json.dumps(dict(source=source)))
            metadata = dict(source=source, sequence_name='demo_clip',
                            coordinate_system=dict(z='up'), input_video_size=[64, 64])
            (motion/'args.yml').write_text(yaml.safe_dump(metadata))
            pose = torch.ones((6, 17, 3))
            pose[..., :2] *= 20
            torch.save(pose, gv/'preprocess/vitpose_raw.pt')
            torch.save(dict(bbx_xyxy=torch.tensor([[10, 10, 40, 50]]*6)), gv/'preprocess/bbx.pt')
            writer = cv2.VideoWriter(str(highres/'clip.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30, (32, 32))
            self.assertTrue(writer.isOpened())
            for _ in range(110):
                writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
            writer.release()
            with (tp/'clip.csv').open('w', newline='') as stream:
                columns = ['global_frame', 'local_frame', 'output_video_name']
                w = csv.DictWriter(stream, fieldnames=columns)
                w.writeheader()
                for i in range(6):
                    w.writerow(dict(global_frame=100+i, local_frame=4+i, output_video_name='clip.mp4'))
            args = SimpleNamespace(video=motion, tp_dir=tp, gvhmr_dir=root/'gv', higher_res_dir=highres)
            result = resolve_inputs(args, 6, 30, 'demo_clip')
            np.testing.assert_array_equal(result['video_frames'], np.arange(100, 106))
            np.testing.assert_array_equal(result['csv_local_frames'], np.arange(4, 10))
            np.testing.assert_allclose(result['pose'][..., :2], 10)
            self.assertFalse((gv/'0_input_video.mp4').exists())
            self.assertFalse((tp/'clip.mp4').exists())
            with self.assertRaisesRegex(ValueError, 'frame ranges disagree'):
                resolve_inputs(args, 7, 30, 'demo_clip')

    def test_debug_video_preserves_results_and_does_not_hold_old_racket_masks(self):
        import cv2
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'source.mp4'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 30, (960, 540))
            self.assertTrue(writer.isOpened())
            for _ in range(10):
                writer.write(np.full((540, 960, 3), 40, dtype=np.uint8))
            writer.release()
            pose = np.ones((6, 17, 3))
            pose[..., :2] = [810, 450]
            pose[:, 10, :2] = [890, 460]
            arrays = dict(video_frame=np.arange(2, 8),
                          keypoints_video_pixels_confidence=pose,
                          player_box_video_pixels=np.tile([700, 320, 920, 520], (6, 1)),
                          visual_sampled=np.array([True]+[False]*5),
                          racket_candidate_count=np.array([1]+[0]*5),
                          nearby_hand_count=np.array([1]+[-1]*5),
                          racket_distances_player_height=np.array([[0, .4]]+[[np.nan, np.nan]]*5),
                          visual_hand=np.array([0]+[-1]*5),
                          wrist_speed_torso_s=np.ones((6, 2)),
                          racket_polygon_xy=np.array([[800, 430], [830, 430], [830, 470], [800, 470]]),
                          racket_polygon_frame=np.array([0]), racket_polygon_offsets=np.array([0, 4]),
                          racket_candidate_confidence=np.array([.8]))
            before = {key: value.copy() for key, value in arrays.items()}
            decision = dict(handedness='left', reason='accepted')
            info = render_debug_video(root/'debug.mp4', arrays, [], decision, source, 30)
            self.assertEqual(info['frame_count'], 6)
            import shutil
            import subprocess
            if shutil.which('ffprobe'):
                codec = subprocess.check_output([
                    'ffprobe', '-v', 'error', '-select_streams', 'v:0',
                    '-show_entries', 'stream=codec_name,pix_fmt', '-of', 'json',
                    str(root/'debug.mp4')], text=True)
                stream = json.loads(codec)['streams'][0]
                self.assertEqual(stream['codec_name'], 'h264')
                self.assertEqual(stream['pix_fmt'], 'yuv420p')
            cap = cv2.VideoCapture(str(root/'debug.mp4'))
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 6)
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 30)
            ok, first = cap.read()
            self.assertTrue(ok)
            ok, second = cap.read()
            self.assertTrue(ok)
            cap.release()
            self.assertGreater(first[:200, :650].std(), 5)  # Text on the black panel.
            self.assertGreater(first[15:130, 470:630].mean(), 30)  # Panel leaves the court visible.
            yellow = lambda frame: ((frame[..., 0] < 100) & (frame[..., 1] > 220) & (frame[..., 2] > 220)).sum()
            self.assertGreater(yellow(first[420:480, 790:840]), 10)
            self.assertEqual(yellow(second[420:480, 790:840]), 0)
            for key in arrays:
                np.testing.assert_array_equal(arrays[key], before[key])
            self.assertEqual(decision, dict(handedness='left', reason='accepted'))
            self.assertIn('Not sampled', debug_frame_status(1, arrays)[0])
            arrays['keypoints_video_pixels_confidence'][0, 9, 2] = .2
            self.assertIn('Wrist confidence', debug_frame_status(0, arrays)[0])

    def test_debug_explains_the_specific_failed_geometry_checks(self):
        event = dict(hand=-1, final_hand=-1, evidence='none', kind='groundstroke_like',
                     geometry_scores=[.4, .8], excursion=[.1, .2], score_ratio=1.2,
                     visual_sample_counts=[0, 0], visual_agreement=0.)
        reasons = ' '.join(debug_event_status(event))
        for reason in ('3D arm score', '3D arm travel', '3D arm-score ratio', 'Too few accepted visual frames'):
            self.assertIn(reason, reasons)


if __name__ == '__main__':
    unittest.main()
