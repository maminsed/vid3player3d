import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from vid2player.tests.test_controller_evaluation import offline_generator_class
from vid2player.utils.incoming_ball_curriculum import IncomingBallCurriculum
from vid2player.utils.return_curriculum import ReturnCurriculum


class IncomingBallTests(unittest.TestCase):
    def setUp(self):
        self.previews = torch.zeros(6, 100, 3)
        self.previews[:, 20, 0] = torch.tensor([-2., -1., 0., 1., 2., -3.])
        self.previews[:5, 20, 1] = -13.0
        self.config = {'distribution_schedule': [{'epoch': 0, 'weights': [.5, .25, .25]}]}

    def test_fixed_config_and_baseline(self):
        folder = Path(__file__).resolve().parents[1] / 'cfg/controller/usopen_train_stage_2'
        baseline, experiment = [yaml.safe_load((folder / f'high_level_2_{i}.yaml').read_text())
                                for i in (15, 17)]
        config = experiment['env']['vid2player'].pop('incoming_ball_curriculum')
        self.assertTrue(config['enabled'])
        train = experiment['params']['config']
        self.assertEqual(train['max_epochs'], 2800)
        for key in ('name', 'description', 'max_epochs'):
            train[key] = baseline['params']['config'][key]
        base = baseline['env']['vid2player']
        updated = experiment['env']['vid2player']
        final = {'forward': .3, 'orientation': 1., 'contact_angle': .5}
        for key, value in final.items():
            self.assertEqual(updated['reward_weights'][key], value)
        curves = []
        for cfg in (baseline, experiment):
            env = cfg['env']['vid2player']
            curves.append(ReturnCurriculum(1, 'cpu', env['return_curriculum'],
                                           env['reward_weights'], env['reward_scales'], ball_radius=.0335))
        for epoch in range(2801):
            for curve in curves:
                curve.set_progress(epoch * 2048 * 64)
            expected = curves[0].weights.copy()
            if epoch > 2200:
                progress = min((epoch - 2200) / 200, 1.)
                expected.update(forward=.5 - .2 * progress, orientation=.5 + .5 * progress,
                                contact_angle=.25 + .25 * progress)
            for key, value in expected.items():
                self.assertAlmostEqual(curves[1].weights[key], value, msg=f'{key} at epoch {epoch}')
        for key in final:
            updated['reward_weights'][key] = base['reward_weights'][key]
            updated['return_curriculum']['weights_schedule'][key] = base['return_curriculum']['weights_schedule'][key]
        self.assertEqual(baseline, experiment)
        sampler = IncomingBallCurriculum(self.previews, config)
        self.assertEqual([r.tolist() for r in sampler.rows], [[0], [1, 2, 3], [4]])
        for epoch in (0, 1600, 2200, 2800):
            sampler.set_epoch(epoch)
            self.assertEqual(sampler.probabilities.tolist(), [.5, .25, .25])

    def test_offline_sampling_and_fixed_order(self):
        with tempfile.TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            path = Path(directory) / 'pool.npy'
            data = np.zeros((6, 307), dtype=np.float32)
            data[:, 0] = np.arange(6)
            data[:, 7:] = self.previews.numpy().reshape(6, -1)
            np.save(path, data)
            generator = offline_generator_class()(path, sample_random=True)
            generator.incoming_curriculum = IncomingBallCurriculum(generator.traj_pool, self.config)
            _, launches, _, _ = generator.generate(10000, True)
            ids = launches[:, 0].long()
            self.assertFalse((ids == 5).any())
            for mask, expected in ((ids == 0, .5), ((ids >= 1) & (ids <= 3), .25), (ids == 4, .25)):
                self.assertAlmostEqual(mask.float().mean().item(), expected, delta=.02)
            fixed = offline_generator_class()(path, sample_random=False, num_envs=1)
            fixed.incoming_curriculum = generator.incoming_curriculum
            for row in range(6):
                self.assertEqual(fixed.generate(1, True, env_ids=torch.tensor([0]))[1][0, 0], row)

    def test_rally_window_and_fallback(self):
        previews = self.previews[0:1].repeat(4000, 1, 1)
        previews[-1] = self.previews[4]
        config = {'distribution_schedule': [{'epoch': 0, 'weights': [1, 0, 0]},
                                            {'epoch': 100, 'weights': [0, 0, 1]}]}
        sampler = IncomingBallCurriculum(previews, config)
        pos = torch.tensor([[0., 12., 1.]]).expand(100, 3)
        indices = sampler.sample(100, pos)
        self.assertTrue(((indices >= 1000) & (indices < 3000)).all())
        sampler.set_epoch(50)
        self.assertEqual(sampler.probabilities.tolist(), [.5, 0., .5])
        sampler.set_epoch(100)
        self.assertTrue((sampler.sample(100, pos) == 3999).all())

    def test_invalid_weights_and_empty_side(self):
        for weights in ([.5, .25], [1, 1, 1], [1, -1, 1], [1, 0, float('nan')]):
            with self.assertRaises(ValueError):
                IncomingBallCurriculum(self.previews, {'distribution_schedule': [{'epoch': 0, 'weights': weights}]})
        with self.assertRaisesRegex(ValueError, 'right'):
            IncomingBallCurriculum(self.previews[:4], self.config)
