"""Exercise epoch schedules and the real checkpoint path without Isaac Gym."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from embodied_pose.agents.im_agent import ImitatorAgent
from embodied_pose.learning.common_agent import CommonAgent
from embodied_pose.learning.lr_schedulers import PiecewiseLinearScheduler
from embodied_pose.models.running_norm import RunningNorm
from embodied_pose.utils.rollout_normalization import build_rollout_normalization
from rl_games.algos_torch.running_mean_std import RunningMeanStd
from rl_games.common.schedulers import IdentityScheduler


CONFIG = Path(__file__).resolve().parents[1] / 'cfg' / 'tennis_im_training_3.yaml'


class LearningRateResumeTests(unittest.TestCase):
    def schedule(self):
        config = yaml.safe_load(CONFIG.read_text())['params']['config']
        self.assertEqual(config['lr_schedule'], 'piecewise_linear')
        return PiecewiseLinearScheduler(config['lr_schedule_points'])

    def agent(self, epoch=0):
        agent = ImitatorAgent.__new__(ImitatorAgent)
        agent.model = nn.Sequential(nn.Linear(2, 2), RunningNorm(2))
        agent.optimizer = torch.optim.Adam(agent.model.parameters(), lr=1e-6)
        agent.model(torch.tensor([[1., 2.], [3., 5.]])).square().sum().backward()
        agent.optimizer.step()
        agent.normalize_input = False
        agent.normalize_value = True
        agent.value_mean_std = RunningMeanStd((1,))
        agent.value_mean_std(torch.tensor([[1.], [3.]]))
        agent.mixed_precision = False
        agent.has_central_value = False
        agent.multi_gpu = False
        agent.ppo_device = 'cpu'
        agent.epoch_num = epoch
        agent.frame = epoch * 262144
        agent.last_mean_rewards = 22.0
        agent.scheduler = self.schedule()
        agent.last_lr = 1e-6
        agent.rollout_normalization = None
        agent.config = {'name': 'tennis_motion_3', 'args': SimpleNamespace()}
        agent.vec_env = SimpleNamespace(get_env_state=lambda: None, set_env_state=Mock())
        return agent

    def test_config_boundaries_and_interpolation(self):
        schedule = self.schedule()
        for epoch, expected in [(0, 1e-6), (7800, 1e-6), (7801, 1.02e-6),
                                (7900, 3e-6), (8000, 5e-6), (9000, 5e-6),
                                (10000, 5e-6), (10500, 3e-6), (11000, 1e-6),
                                (12000, 1e-6), (13000, 1e-6)]:
            with self.subTest(epoch=epoch):
                self.assertAlmostEqual(schedule.rate_at(epoch), expected, places=14)

    def test_minibatch_calls_do_not_advance_schedule_or_change_entropy(self):
        schedule = self.schedule()
        for _ in range(100):
            self.assertEqual(schedule.update(1e-3, .07, 7900, 0, -1), (3e-6, .07))

    def test_invalid_schedule_rejected(self):
        for points in [[], [[0, 1e-6]], [[2, 1e-6], [1, 2e-6]],
                       [[0, 1e-6], [0, 2e-6]], [[-1, 1e-6], [1, 2e-6]],
                       [[0, 1e-6], [1.5, 2e-6]], [[0, 0], [1, 2e-6]],
                       [[0, 1e-6], [1, float('nan')]]]:
            with self.subTest(points=points), self.assertRaises(ValueError):
                PiecewiseLinearScheduler(points)

    def test_latest_restores_weights_adam_normalizers_and_counters(self):
        source = self.agent(7800)
        checkpoint = source.get_full_state_weights()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tennis_motion_3_latest.pth'
            torch.save(checkpoint, path)
            resumed = self.agent()
            resumed.network_path = directory
            resumed.restore('latest')
        self.assertEqual(resumed.epoch_num, 7800)
        self.assertEqual(resumed.frame, 7800 * 262144)
        self.assertEqual(resumed.last_mean_rewards, 22.)
        self.assertEqual(resumed.last_lr, 1e-6)
        for key, value in source.model.state_dict().items():
            torch.testing.assert_close(resumed.model.state_dict()[key], value)
        for key, value in source.value_mean_std.state_dict().items():
            torch.testing.assert_close(resumed.value_mean_std.state_dict()[key], value)
        for key, state in source.optimizer.state_dict()['state'].items():
            for field, value in state.items():
                torch.testing.assert_close(resumed.optimizer.state_dict()['state'][key][field], value)
        resumed.epoch_num += 1
        # The real epoch entry point must set LR before delegating to PPO.
        def check_before_ppo():
            self.assertAlmostEqual(resumed.optimizer.param_groups[0]['lr'], 1.02e-6)
            return {'checked': True}
        with patch.object(CommonAgent, 'train_epoch', side_effect=check_before_ppo):
            self.assertEqual(resumed.train_epoch(), {'checked': True})

    def test_resume_mid_decay_overrides_saved_optimizer_lr_immediately(self):
        source = self.agent(10500)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pth'
            torch.save(source.get_full_state_weights(), path)
            resumed = self.agent()
            resumed.restore(str(path))
        self.assertAlmostEqual(resumed.last_lr, 3e-6)
        self.assertAlmostEqual(resumed.optimizer.param_groups[0]['lr'], 3e-6)

    def test_resumed_epoch_combines_lr_and_post_ppo_cumulative_update(self):
        source = self.agent(7800)
        resumed = self.agent()
        settings = yaml.safe_load(CONFIG.read_text())['params']['config']['observation_normalization']
        norm = resumed.model[1]
        resumed.rollout_normalization = build_rollout_normalization(norm, settings)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pth'
            torch.save(source.get_full_state_weights(), path)
            resumed.restore(str(path))
        before = {key: value.clone() for key, value in norm.state_dict().items()}
        resumed.epoch_num += 1
        fresh = torch.tensor([[2., 3.], [4., 5.]])
        def ppo_epoch():
            self.assertAlmostEqual(resumed.optimizer.param_groups[0]['lr'], 1.02e-6)
            resumed.rollout_normalization.observe(fresh)
            for _ in range(6):
                resumed.model.train()(fresh)
            for key, value in before.items():
                self.assertTrue(torch.equal(norm.state_dict()[key], value))
            return {'update_time': 0., 'total_time': 0.}
        with patch.object(CommonAgent, 'train_epoch', side_effect=ppo_epoch):
            resumed.train_epoch()
        self.assertEqual(norm.n.item(), before['n'].item() + len(fresh))
        # The prior statistics describe the fixture's linear-layer outputs.
        torch.testing.assert_close(norm.mean, .5 * (before['mean'] + fresh.mean(0)))
        expected_var = (.5 * before['var'] + .5 * fresh.var(0, unbiased=False) +
                        .25 * (fresh.mean(0) - before['mean']).square())
        torch.testing.assert_close(norm.var, expected_var)

    def test_other_schedules_keep_restored_optimizer_lr(self):
        source = self.agent(50)
        source.optimizer.param_groups[0]['lr'] = 2e-6
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pth'
            torch.save(source.get_full_state_weights(), path)
            resumed = self.agent()
            resumed.scheduler = IdentityScheduler()
            resumed.restore(str(path))
        self.assertEqual(resumed.last_lr, 2e-6)

    def test_train_setup_preserves_restored_bookkeeping(self):
        agent = self.agent(7800)
        agent.init_tensors = Mock()
        agent.env_reset = Mock(return_value=None)
        agent.batch_size_envs = 262144
        class StopBeforeTraining(Exception):
            pass
        agent._init_train = Mock(side_effect=StopBeforeTraining)
        with self.assertRaises(StopBeforeTraining):
            agent.train()
        self.assertEqual(agent.frame, 7800 * 262144)
        self.assertEqual(agent.epoch_num, 7800)
        self.assertEqual(agent.last_mean_rewards, 22.)


if __name__ == '__main__':
    unittest.main()
