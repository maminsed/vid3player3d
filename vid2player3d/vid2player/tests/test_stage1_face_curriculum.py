"""Opt-in signed alignment, physical eligibility, and run-10 curriculum checks."""
import math
import unittest
from types import SimpleNamespace as NS

import torch
import yaml

from vid2player.tests.test_controller_baseline import ROOT, definitions
from vid2player.tests import test_orientation_faces as face_tests
from vid2player.utils.racket_orientation import resolve_orientation
from vid2player.utils.return_curriculum import ReturnCurriculum
from vid2player.utils.racket_diagnostics import racket_state_snapshot


class Stage1FaceCurriculumTests(unittest.TestCase):
    def helper(self, angles, **settings):
        helper, racket, ball, _ = face_tests.OrientationFaceTests().fixture(lateral=[-.8]*len(angles))
        helper.settings = resolve_orientation(dict(gate_mode='player_reach', face_mode='lateral',
            score_mode='signed_alignment', contact_gate_enabled=True, **settings))
        theta = torch.tensor(angles)*math.pi/180
        racket[:, 3] = torch.sin(theta/2)
        racket[:, 6] = torch.cos(theta/2)
        return helper, racket, ball

    def test_signed_alignment_and_narrow_gate_latch_preimpact_pose(self):
        helper, racket, ball = self.helper([0, 60, 80, 82.5, 85, 90, 120, 180])
        expected = torch.cos(torch.tensor([0,60,80,82.5,85,90,120,180])*math.pi/180)
        torch.testing.assert_close(helper.score(racket, ball, ball[:,:3]), expected, atol=1e-6, rtol=1e-6)
        helper.record_contact(torch.ones(8,dtype=torch.bool),ball,racket)
        torch.testing.assert_close(helper.contact_eligibility,
            torch.tensor([1.,1.,1.,.5,0.,0.,0.,0.]), atol=1e-5, rtol=1e-5)
        before = helper.contact_eligibility.clone()
        racket[:,3:7] = torch.tensor([0.,0.,0.,1.])
        helper.record_contact(torch.ones(8,dtype=torch.bool),ball,racket)
        torch.testing.assert_close(helper.contact_eligibility,before)
        helper.reset(torch.tensor([0]))
        self.assertEqual(helper.contact_eligibility[0],0)

    def test_unknown_face_gets_no_signed_score_or_contact_bonus(self):
        helper,racket,ball = self.helper([0])
        helper.face_sign.zero_()
        self.assertEqual(helper.score(racket,ball,ball[:,:3]).item(),0)
        helper.record_contact(torch.tensor([True]),ball,racket)
        self.assertEqual(helper.contact_eligibility.item(),0)

    def test_live_controller_passes_preimpact_eligibility_and_keeps_orientation_penalty(self):
        helper,racket,ball = self.helper([0,180])
        obj=ReturnCurriculum(2,'cpu',{'orientation':vars(helper.settings)},
            {'pos':0.,'contact':.5,'orientation':2.,'orientation_preparation':.02}, {}, ball_radius=.0335)
        namespace=definitions(ROOT/'env/tasks/physics_mvae_controller.py',
            {'PhysicsMVAEController','compute_reward_reach'},
            {'torch':torch,'math':math,'racket_state_snapshot':racket_state_snapshot})
        task=object.__new__(namespace['PhysicsMVAEController'])
        task.cfg_v2p={'reward_type':'return_curriculum'}
        task._return_curriculum,task._racket_orientation=obj,helper
        task._reward_weights,task._reward_scales=obj.weights,obj.scales
        task._phase_pred,task._tar_action=torch.full((2,),3.),torch.ones(2,dtype=torch.long)
        task._racket_pos=task._ball_pos=ball[:,:3]
        task._ball_vel=ball[:,7:10]
        task._est_bounce_valid=torch.zeros(2,dtype=torch.bool)
        task._target_bounce_pos=helper.target
        task._mvae_player=NS(_swing_type=torch.full((2,),-1))
        task.rew_buf=torch.zeros(2)
        player=NS(_has_racket_ball_contact_now=torch.ones(2,dtype=torch.bool),
            _has_bounce_now=torch.zeros(2,dtype=torch.bool),_bounce_pos=ball[:,:3],
            _ball_root_states=ball,_contact_env_ids=torch.arange(2),_contact_racket_ids=0,
            _rigid_body_pos_origin=racket[:,:3].reshape(2,1,3),
            _rigid_body_rot_origin=racket[:,3:7].reshape(2,1,4),
            _rigid_body_vel_origin=racket[:,7:10].reshape(2,1,3),
            _rigid_body_ang_vel_origin=racket[:,10:13].reshape(2,1,3))
        task._physics_player=NS(task=player)
        helper.record_contact(torch.ones(2,dtype=torch.bool),ball,racket)
        task._compute_reward(None)
        torch.testing.assert_close(task.rew_buf,torch.tensor([1.5,-1.]))
        task._compute_reward(None)
        torch.testing.assert_close(task.rew_buf,torch.zeros(2))

    def test_gate_preserves_negative_forward_physical_events_and_later_eligibility(self):
        obj = ReturnCurriculum(3,'cpu',{'orientation':{
            'gate_mode':'player_reach','face_mode':'lateral','contact_gate_enabled':True},
            'forward_reward_mode':'signed_linear'}, {'orientation':1.}, {}, ball_radius=.0335)
        ball = torch.tensor([[0.,-1.,2.]]).repeat(3,1)
        obj.reset(torch.arange(3),ball)
        velocity = torch.tensor([[0.,10.,0.],[0.,10.,0.],[0.,-10.,0.]])
        yes, no = torch.ones(3,dtype=torch.bool), torch.zeros(3,dtype=torch.bool)
        with self.assertRaises(ValueError):
            obj.step(ball,velocity,yes,no,ball,ball,no,orientation_reward=torch.zeros(3))
        events = obj.step(ball,velocity,yes,no,ball,ball,no,
            orientation_reward=torch.zeros(3),contact_eligibility=torch.tensor([1.,.5,0.]))
        torch.testing.assert_close(events[:,0],torch.tensor([1.,.5,0.]))
        torch.testing.assert_close(events[:,1],torch.tensor([1.,.5,-1.]))
        self.assertTrue(obj.hit.all())
        # Repeated contact cannot repay; gate remains tied to the first impact.
        ball[:,1] = 1.
        events = obj.step(ball,velocity,yes,no,ball,ball,no,
            orientation_reward=torch.zeros(3),contact_eligibility=torch.ones(3))
        torch.testing.assert_close(events[:,0],torch.zeros(3))
        torch.testing.assert_close(events[:,2],torch.tensor([1.,.5,0.]))
        obj.reset(torch.tensor([1]),ball[1:2])
        self.assertEqual(obj.contact_eligibility[1],0)

    def test_run10_schedule_and_legacy_defaults(self):
        cfg=yaml.safe_load((ROOT/'cfg/controller/usopen_train_stage_1/high_level_10.yaml').read_text())
        v=cfg['env']['vid2player']
        self.assertEqual(v['residual_dof_scale'],[1.,.4,.4])
        obj=ReturnCurriculum(1,'cpu',v['return_curriculum'],v['reward_weights'].copy(),
                             v['reward_scales'].copy(),ball_radius=.0335)
        for epoch,expected in [(0,(1.,0.,.05,.02)),(100,(1.,0.,.05,.02)),
                               (450,(.64,.2,2.,.2)),(600,(.1,.5,2.,.2)),
                               (1000,(.1,.5,2.,.2))]:
            obj.set_progress(epoch*2048*64)
            for key,value in zip(('pos','contact','orientation','orientation_preparation'),expected):
                self.assertAlmostEqual(obj.weights[key],value)
            self.assertEqual(obj.weights['forward'],0)
        old=yaml.safe_load((ROOT/'cfg/controller/usopen_train_stage_1/high_level_9.yaml').read_text())['env']['vid2player']
        legacy=ReturnCurriculum(1,'cpu',old['return_curriculum'],old['reward_weights'].copy(),
                                old['reward_scales'].copy(),ball_radius=.0335)
        self.assertFalse(legacy.gate_contact_rewards)
        self.assertEqual(legacy.orientation_settings.score_mode,'positive')
        legacy.set_progress(1000*2048*64)
        self.assertEqual(legacy.weights['pos'],.5)
        self.assertEqual(legacy.weights['orientation'],.5)

    def test_invalid_opt_in_settings(self):
        for settings in [{'contact_gate_enabled':1}, {'contact_gate_enabled':True},
                         {'score_mode':'signed_alignment'}, {'edge_transition_deg':0},
                         {'edge_exclusion_deg':85,'edge_transition_deg':5}]:
            with self.subTest(settings=settings),self.assertRaises(ValueError):
                resolve_orientation(settings)


if __name__ == '__main__':
    unittest.main()
