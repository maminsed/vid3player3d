"""CPU checks for branch clocks and independent physical orientation rewards."""
import math
import time
from types import SimpleNamespace as NS
import unittest

import torch
import yaml

from vid2player.tests.test_controller_baseline import ROOT, definitions
from vid2player.tests import test_racket_orientation as orientation_tests
from vid2player.utils.racket_diagnostics import racket_state_snapshot
from vid2player.utils.return_curriculum import ReturnCurriculum
from vid2player.utils.training_io import initialize_training_progress


class BranchProgressTests(unittest.TestCase):
    def agent(self, **config):
        return NS(config=config, max_epochs=2200, batch_size_envs=2048*64,
                  epoch_num=0, frame=0)

    def test_fresh_branch_offsets_frames_and_default_still_starts_at_zero(self):
        agent = self.agent(startEpoch=2000)
        initialize_training_progress(agent)
        self.assertEqual(agent.epoch_num, 2000)
        self.assertEqual(agent.frame, 262144000)
        fresh = self.agent()
        initialize_training_progress(fresh)
        self.assertEqual((fresh.epoch_num, fresh.frame), (0, 0))
        for start in (-1, 1.5, True, '2000', 2200):
            with self.subTest(start=start), self.assertRaises(ValueError):
                initialize_training_progress(self.agent(startEpoch=start))

    def test_resume_preserves_restored_clock_without_applying_offset(self):
        agent = self.agent(startEpoch=2000, load_checkpoint=True)
        agent.epoch_num, agent.frame = 2025, 265420800
        initialize_training_progress(agent)
        self.assertEqual((agent.epoch_num, agent.frame), (2025, 265420800))

    def test_training_loop_loads_weights_and_uses_shifted_clock_before_first_rollout(self):
        namespace = definitions(ROOT/'agents/v2p_agent.py', {'V2PAgent'}, {
            'common_agent':NS(CommonAgent=object), 'time':time,
            'initialize_training_progress':initialize_training_progress})
        agent = object.__new__(namespace['V2PAgent'])
        agent.config = {'args':NS(tmp=True), 'startEpoch':2000,
                        'pretrained_model_cp':'source.pth'}
        agent.max_epochs, agent.batch_size_envs = 2200, 2048*64
        agent.epoch_num, agent.frame, agent.multi_gpu = 0, 0, False
        loaded, schedule_frames, epochs = [], [], []
        agent.init_tensors = agent._init_train = lambda: None
        agent.env_reset = lambda: {}
        agent.load_pretrained = loaded.append
        agent.task = NS(set_reward_schedule_progress=schedule_frames.append,
                        pre_epoch=epochs.append)
        def update_epoch():
            agent.epoch_num += 1
            return agent.epoch_num
        class RolloutReached(Exception):
            pass
        def stop_before_simulation():
            raise RolloutReached
        agent.update_epoch, agent.train_epoch = update_epoch, stop_before_simulation
        with self.assertRaises(RolloutReached):
            agent.train()
        self.assertEqual(loaded, ['source.pth'])
        self.assertEqual(schedule_frames, [262144000])
        self.assertEqual(epochs, [2000])
        self.assertEqual(agent.epoch_num, 2001)

    def test_experiment_continues_source_rewards_with_only_negative_face_change(self):
        path = ROOT/'cfg/controller/usopen_train_stage_2/high_level_2_11.yaml'
        cfg = yaml.safe_load(path.read_text())
        settings = cfg['env']['vid2player']
        train = cfg['params']['config']
        self.assertFalse(cfg['params']['load_checkpoint'])
        self.assertEqual(train['startEpoch'], 2000)
        self.assertEqual(train['max_epochs']-train['startEpoch'], 200)
        self.assertTrue(train['pretrained_model_cp'].endswith('high_level_2_8_epoch02000.pth'))
        source = yaml.safe_load((ROOT/'cfg/controller/usopen_train_stage_2/high_level_2_8.yaml').read_text())['env']['vid2player']
        self.assertEqual(settings['reward_weights'], source['reward_weights'])
        self.assertEqual(settings['reward_scales'], source['reward_scales'])
        expected = source['return_curriculum']
        expected['orientation'].update(wrong_face_scale=-.5, reward_mode='preparation_and_impact')
        self.assertEqual(settings['return_curriculum'], expected)
        obj = ReturnCurriculum(1, 'cpu', settings['return_curriculum'],
            dict(settings['reward_weights']), dict(settings['reward_scales']), ball_radius=.0335)
        self.assertFalse(obj.separate_orientation_preparation)
        self.assertEqual(obj.orientation_settings.wrong_face_scale, -.5)
        self.assertEqual(obj.orientation_settings.reward_mode, 'preparation_and_impact')
        self.assertEqual(obj.orientation_settings.score_mode, 'positive')
        for epoch in (2000, 2100, 2200):
            obj.set_progress(epoch*2048*64)
            self.assertEqual({k for k,v in obj.weights.items() if v},
                             {'net', 'target', 'orientation'})
            for name, expected in {'net':1., 'target':1., 'orientation':.1}.items():
                self.assertAlmostEqual(obj.weights[name], expected)

    def test_2_13_branches_at_1600_with_the_same_return_gate_and_contact_fade(self):
        configs = ROOT/'cfg/controller/usopen_train_stage_2'
        source, branch = [
            yaml.safe_load((configs/f'high_level_2_{version}.yaml').read_text())
            for version in (12, 13)
        ]
        train = branch['params']['config']
        self.assertFalse(branch['params']['load_checkpoint'])
        self.assertEqual(train['startEpoch'], 1600)
        self.assertTrue(train['pretrained_model_cp'].endswith('high_level_2_12_epoch01600.pth'))
        baseline, experiment = [
            ReturnCurriculum(1, 'cpu', v['return_curriculum'], dict(v['reward_weights']),
                             dict(v['reward_scales']), ball_radius=.0335)
            for v in (source['env']['vid2player'], branch['env']['vid2player'])
        ]
        self.assertTrue(baseline.gate_contact_rewards and experiment.gate_contact_rewards)
        for epoch, clean_weight in [(1600, .5), (1700, .3), (1800, .1), (2200, .1)]:
            frame = epoch * branch['env']['numEnvs'] * train['horizon_length']
            for curriculum in (baseline, experiment):
                curriculum.set_progress(frame)
            self.assertAlmostEqual(experiment.weights['clean_contact'], clean_weight)
            self.assertEqual(experiment.scales, baseline.scales)
            for name, weight in baseline.weights.items():
                if name != 'clean_contact':
                    self.assertEqual(experiment.weights[name], weight)


class SeparateOrientationTests(unittest.TestCase):
    def test_positive_impact_curve_and_soft_contact_blend_keep_signed_preparation_and_gate(self):
        helper, racket, ball = orientation_tests.RacketOrientationTests().fixture(
            6, settings={'gate_mode':'player_reach', 'face_mode':'lateral',
                         'score_mode':'signed_alignment', 'impact_score_mode':'positive',
                         'angle_tolerance_deg':25., 'angle_falloff_deg':35.,
                         'impact_clean_contact_blend':.5, 'wrong_face_scale':-.1,
                         'contact_gate_enabled':True})
        helper.face_sign[:] = torch.tensor([1., 1., 1., -1., 0., 1.])
        outgoing = (helper.target-ball[:, :3])/helper.settings.flight_time_s
        outgoing[:, 2] += helper.ball_radius/helper.settings.flight_time_s + .5*9.81*helper.settings.flight_time_s
        ball[:, 7:10] = outgoing - torch.tensor([0., 20., 0.])
        angles = torch.tensor([0., 0., 55.6, 0., 0., 61.])*math.pi/180
        racket[:, 3] = torch.sin(angles/2)
        racket[:, 6] = torch.cos(angles/2)
        torch.testing.assert_close(helper.score(racket, ball, ball[:, :3]),
                                   helper.face_sign * angles.cos())
        helper.record_contact(torch.ones(6, dtype=torch.bool), ball, racket,
                              clean_contact=torch.tensor([1., 0., 0., 0., 1., 1.]))
        helper.step(racket, ball)
        torch.testing.assert_close(helper.impact_reward,
                                   torch.tensor([.5, .25, .25 * (60-55.6)/35, -.05, 0., 0.]))
        torch.testing.assert_close(helper.contact_eligibility, torch.tensor([1., 1., 1., 0., 0., 1.]))

    def test_live_controller_weights_preparation_then_impact_without_double_payment(self):
        helper, racket, ball = orientation_tests.RacketOrientationTests().fixture()
        namespace = definitions(ROOT/'env/tasks/physics_mvae_controller.py',
            {'PhysicsMVAEController', 'compute_reward_reach'},
            {'torch':torch, 'math':math, 'racket_state_snapshot':racket_state_snapshot})
        task = object.__new__(namespace['PhysicsMVAEController'])
        obj = ReturnCurriculum(1, 'cpu', {},
            {'orientation':2., 'orientation_preparation':.1}, {}, ball_radius=.0335)
        task.cfg_v2p = {'reward_type':'return_curriculum'}
        task._return_curriculum, task._racket_orientation = obj, helper
        task._reward_weights, task._reward_scales = obj.weights, obj.scales
        task._phase_pred, task._tar_action = torch.tensor([3.]), torch.ones(1,dtype=torch.long)
        task._racket_pos = task._ball_pos = ball[:,:3]
        task._ball_vel = ball[:,7:10]
        task._est_bounce_valid = torch.tensor([False])
        task._target_bounce_pos = helper.target
        task._mvae_player = NS(_swing_type=torch.tensor([-1]))
        task.rew_buf = torch.zeros(1)
        player = NS(_has_racket_ball_contact_now=torch.tensor([False]),
            _has_bounce_now=torch.tensor([False]), _bounce_pos=ball[:,:3],
            _ball_root_states=ball, _contact_env_ids=torch.tensor([0]), _contact_racket_ids=0,
            _rigid_body_pos_origin=racket[:,:3].reshape(1,1,3),
            _rigid_body_rot_origin=racket[:,3:7].reshape(1,1,4),
            _rigid_body_vel_origin=racket[:,7:10].reshape(1,1,3),
            _rigid_body_ang_vel_origin=racket[:,10:13].reshape(1,1,3))
        task._physics_player = NS(task=player)
        task._compute_reward(None)
        self.assertGreater(helper.preparation_reward.item(), 0)
        self.assertEqual(helper.impact_reward.item(), 0)
        self.assertAlmostEqual(task.rew_buf.item(), .1*helper.preparation_reward.item())
        self.assertEqual(task._sub_rewards_names.split(',')[-2:],
                         ['orientation_reward', 'orientation_preparation_reward'])
        preparation_total = helper.preparation_total.clone()
        helper.record_contact(torch.tensor([True]), ball, racket)
        player._has_racket_ball_contact_now[:] = True
        task._compute_reward(None)
        self.assertEqual(helper.preparation_reward.item(), 0)
        self.assertAlmostEqual(task.rew_buf.item(), 1.)
        torch.testing.assert_close(obj.orientation_total, preparation_total+helper.impact_total)
        task._compute_reward(None)
        self.assertEqual(task.rew_buf.item(), 0)
        helper.reset(torch.tensor([0]))
        self.assertEqual(helper.preparation_reward.item(), 0)
        self.assertEqual(helper.impact_reward.item(), 0)

    def test_preparation_can_be_scheduled_independently_and_is_required_when_split(self):
        obj = ReturnCurriculum(1, 'cpu', {'weights_schedule':{
            'orientation_preparation':{'start':.02, 'end':.01,
                                       'start_frame':0, 'end_frame':100}}},
            {'orientation':.2}, {}, ball_radius=.0335)
        obj.set_progress(50)
        self.assertAlmostEqual(obj.weights['orientation_preparation'], .015)
        self.assertEqual(obj.weights['orientation'], .2)
        pos, mask = torch.zeros(1,3), torch.zeros(1,dtype=torch.bool)
        args = (pos,pos,mask,mask,pos,pos,mask)
        with self.assertRaises(ValueError):
            obj.step(*args, orientation_reward=torch.tensor([.5]))
        events = obj.step(*args, orientation_reward=torch.tensor([.5]),
                          orientation_preparation_reward=torch.tensor([-.25]))
        torch.testing.assert_close(events[:,-2:], torch.tensor([[.5,-.25]]))
        self.assertEqual(obj.orientation_total.item(), .25)


if __name__ == '__main__':
    unittest.main()
