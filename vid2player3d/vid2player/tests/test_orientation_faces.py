"""Opt-in face selection: side, lock lifetime, bounded scores and logging."""
import unittest
import torch
import yaml

from vid2player.tests import test_racket_orientation as archived
from vid2player.tests.test_controller_baseline import ROOT, definitions
from vid2player.utils.racket_orientation import resolve_orientation


class OrientationFaceTests(unittest.TestCase):
    def fixture(self, scale=0., righthand=True, lateral=None):
        lateral = [-.8, .8, 0., .8] if lateral is None else lateral
        count = len(lateral)
        helper, racket, ball = archived.RacketOrientationTests().fixture(count, settings={
            'gate_mode': 'player_reach', 'face_mode': 'lateral', 'wrong_face_scale': scale})
        helper.reset(torch.arange(count))
        trajectory = ball[:, None, :3].repeat(1, 100, 1)
        trajectory[:, :, 0] = torch.tensor(lateral)[:, None]
        root = racket[:, :3].clone()
        def prepare(root=root, actual=None, loaded=True):
            helper.prepare(torch.zeros(count), torch.ones(count, dtype=torch.bool),
                trajectory[:, 0], helper.target, torch.ones(count, dtype=torch.bool),
                torch.zeros(count, dtype=torch.bool), root=root, root_velocity=torch.zeros(count,3),
                trajectory=trajectory, clock=torch.zeros(count, dtype=torch.long),
                ball_position=trajectory[:, 0] if actual is None else actual,
                loaded=torch.full((count,), loaded), righthand=righthand)
        # reset() cleared the target, so restore it before preparing.
        helper.target[:] = torch.tensor([0.,10.,0.])
        prepare()
        outgoing = (helper.target-ball[:, :3])/helper.settings.flight_time_s
        outgoing[:, 2] += .0335/helper.settings.flight_time_s+.5*9.81*helper.settings.flight_time_s
        ball[:, 7:10] = outgoing-torch.tensor([0.,20.,0.])
        return helper, racket, ball, prepare

    def test_forehand_backhand_and_centerline(self):
        helper, racket, ball, _ = self.fixture()
        self.assertEqual(helper.stroke.tolist(), [2,1,0,1])
        self.assertEqual(helper.face_sign.tolist(), [1,-1,0,-1])
        torch.testing.assert_close(helper.score(racket,ball,ball[:,:3]), torch.tensor([1.,0.,1.,0.]))
        racket[:, 3:7] = torch.tensor([0.,0.,1.,0.])  # normal now -Y
        torch.testing.assert_close(helper.score(racket,ball,ball[:,:3]), torch.tensor([0.,1.,1.,1.]))
        left, _, _, _ = self.fixture(righthand=False)
        self.assertEqual(left.stroke.tolist(), [1,2,0,2])
        self.assertEqual(left.face_sign.tolist(), [1,-1,0,-1])

    def test_lock_survives_movement_and_partial_reset(self):
        helper, racket, ball, prepare = self.fixture()
        self.assertTrue(helper.locked.all())
        original = helper.face_sign.clone()
        moved = racket[:,:3].clone(); moved[:,0] = 2.
        prepare(root=moved)
        torch.testing.assert_close(helper.face_sign, original)
        helper.reset(torch.tensor([1]))
        self.assertEqual(helper.stroke.tolist(), [2,0,0,1])
        prepare(root=moved)
        self.assertEqual(helper.stroke.tolist(), [2,2,0,1])
        self.assertEqual(helper.face_sign.tolist(), [1,1,0,-1])
        helper.reset(torch.arange(4))
        prepare(actual=ball[:,:3]+100)
        self.assertFalse(helper.locked.any())
        self.assertFalse(helper.stroke.any())
        prepare(loaded=False)
        self.assertFalse(helper.stroke.any())

    def test_wrong_face_scale_and_archived_score(self):
        for scale in [-1.,-.5,-.25,0.,.5,1.]:
            helper,racket,ball,_ = self.fixture(scale)
            scores=helper.score(racket,ball,ball[:,:3])
            torch.testing.assert_close(scores,torch.tensor([1.,scale,1.,scale]))
            if scale==1:
                old,_,_=archived.RacketOrientationTests().fixture(4)
                old.target.copy_(helper.target)
                torch.testing.assert_close(scores, old.score(racket,ball,ball[:,:3]),rtol=0,atol=0)
        default=resolve_orientation()
        self.assertEqual(default.face_mode,'unsigned')
        for spec in [{'face_mode':'bad'}, {'face_mode':'lateral'},
                     {'wrong_face_scale':-1.01},{'wrong_face_scale':1.01},
                     {'wrong_face_scale':True},{'wrong_face_scale':float('nan')}]:
            with self.subTest(spec=spec),self.assertRaises(ValueError):resolve_orientation(spec)

    def test_zero_wrong_face_preparation_impact_and_logging(self):
        helper,racket,ball,prepare=self.fixture()
        helper.start[:]=helper.end[:]=0.;helper.now[:]=-helper.dt
        reward=helper.step(racket,ball)
        self.assertGreater(reward[0],0)
        self.assertEqual(reward[1],0)
        helper.record_contact(torch.ones(4,dtype=torch.bool),ball,racket)
        impact=helper.step(racket,ball)
        torch.testing.assert_close(impact,torch.tensor([.5,0.,.5,0.]))
        self.assertTrue((reward>=0).all())
        stats=helper.stats(torch.ones(4,dtype=torch.bool))
        summarize=definitions(ROOT/'agents/v2p_agent.py',{'summarize_task_stats'}, {})['summarize_task_stats']
        metrics=summarize(stats)
        self.assertEqual(metrics['orientation_face/classified_shot_rate'],.75)
        self.assertAlmostEqual(metrics['orientation_face/wrong_face_contact_rate'],2/3)
        self.assertEqual(metrics['orientation_face/forehand_wrong_face_contact_rate'],1.)
        self.assertEqual(metrics['orientation_face/backhand_wrong_face_contact_rate'],0.)
        self.assertAlmostEqual(metrics['orientation_face/wrong_face_preparation_rate'],2/3)
        self.assertAlmostEqual(metrics['orientation_face/face_score_at_contact'],1/3)
        self.assertEqual(metrics['orientation_face/plane_score_at_contact'],1.)
        helper.reset(torch.tensor([1]))
        self.assertEqual(helper.contact_plane_score[1],0)
        self.assertEqual(helper.preparation_face_steps[1],0)

    def test_negative_wrong_face_impact_survives_curriculum_weighting(self):
        helper, racket, ball, _ = self.fixture(-.5)
        helper.record_contact(torch.ones(4,dtype=torch.bool), ball, racket)
        helper.settings = resolve_orientation({**vars(helper.settings), 'reward_mode':'impact_only'})
        impact = helper.step(racket, ball)
        torch.testing.assert_close(impact, torch.tensor([.5,-.25,.5,-.25]))
        obj = archived.ReturnCurriculum(4, 'cpu', {}, {'orientation':.2}, {}, ball_radius=.0335)
        mask = torch.zeros(4,dtype=torch.bool)
        events = obj.step(ball[:,:3], ball[:,7:10], ~mask, mask,
            ball[:,:3], helper.target, mask, orientation_reward=impact)
        torch.testing.assert_close(events[:,-1]*obj.weights['orientation'],
                                   torch.tensor([.1,-.05,.1,-.05]))

    def test_crossover_diagnostic_and_first_contact_latch(self):
        helper,racket,ball,prepare=self.fixture()
        moved=racket[:,:3].clone();moved[:,0]=-2.
        prepare(root=moved)
        helper.record_contact(torch.ones(4,dtype=torch.bool),ball,racket)
        self.assertEqual(helper.contact_lateral_crossed.tolist(),[True,False,False,False])
        original=helper.contact_alignment.clone()
        racket[:,3:7]=torch.tensor([0.,0.,1.,0.])
        helper.record_contact(torch.ones(4,dtype=torch.bool),ball,racket)
        torch.testing.assert_close(helper.contact_alignment,original)

    def test_lateral_configs_and_backward_compatible_reward_modes(self):
        cfg=yaml.safe_load((ROOT/'cfg/controller/usopen_train_stage_2/high_level_2_8.yaml').read_text())
        settings=resolve_orientation(cfg['env']['vid2player']['return_curriculum']['orientation'])
        self.assertEqual(settings.face_mode,'lateral')
        self.assertEqual(settings.wrong_face_scale,0.)
        self.assertEqual(settings.score_mode,'positive')
        for path in (ROOT/'cfg/controller').rglob('*.yaml'):
            data=yaml.safe_load(path.read_text()) or {}
            orientation=data.get('env',{}).get('vid2player',{}).get('return_curriculum',{}).get('orientation',{})
            settings=resolve_orientation(orientation)
            lateral=path.name in ('high_level_8.yaml','high_level_9.yaml','high_level_10.yaml',
                                 'high_level_2_8.yaml','high_level_2_9.yaml','high_level_2_10.yaml','high_level_2_11.yaml',
                                 'high_level_2_12.yaml')
            self.assertEqual(settings.face_mode,'lateral' if lateral else 'unsigned',str(path))
            self.assertEqual(settings.reward_mode,
                'impact_only' if path.name=='high_level_2_10.yaml' else 'preparation_and_impact',str(path))


if __name__=='__main__':unittest.main()
