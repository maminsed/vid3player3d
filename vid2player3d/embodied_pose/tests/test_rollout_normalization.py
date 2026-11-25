"""CPU checks for PPO normalization consistency and the legacy default."""
from pathlib import Path
import sys
import unittest

import torch
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from embodied_pose.models.running_norm import RunningNorm
from embodied_pose.utils.rollout_normalization import RolloutNormalization, build_rollout_normalization


class RolloutNormalizationTests(unittest.TestCase):
    def norm(self):
        norm = RunningNorm(2)
        norm.load_state_dict({'n': torch.tensor(34603008000), 'mean': torch.zeros(2),
                              'var': torch.ones(2), 'std': torch.ones(2)})
        return norm

    def policy(self, norm, gain=1.):
        def evaluate(x):
            mu = norm(x) * gain
            return mu, torch.full_like(mu, -1.756)
        return evaluate

    def test_legacy_default_matches_original_formula(self):
        norm = self.norm().train()
        x = torch.tensor([[1., 2.], [3., 8.]])
        old = {k: v.clone() for k, v in norm.state_dict().items()}
        batch_var, batch_mean = torch.var_mean(x, dim=0, unbiased=False)
        weight = old['n'].float() / (len(x) + old['n']).float()
        var = weight * old['var'] + (1 - weight) * batch_var + weight * (1 - weight) * (batch_mean - old['mean']).square()
        mean = weight * old['mean'] + (1 - weight) * batch_mean
        expected = ((x - mean) / (var.sqrt() + 1e-8)).clamp(-5, 5)
        self.assertTrue(torch.equal(norm(x), expected))
        self.assertEqual(int(norm.n), int(old['n']) + len(x))
        self.assertEqual(set(norm.state_dict()), set(old))

    def test_frozen_applies_checkpoint_statistics_while_policy_trains(self):
        norm = self.norm()
        norm.mean.copy_(torch.tensor([1., -2.]))
        norm.var.copy_(torch.tensor([4., 9.]))
        norm.std.copy_(torch.tensor([2., 3.]))
        adapter = build_rollout_normalization(norm, {'update_timing': 'frozen'})
        saved = {key: value.clone() for key, value in norm.state_dict().items()}
        actor = torch.nn.Linear(2, 1)
        initial_weight = actor.weight.detach().clone()
        optimizer = torch.optim.SGD(actor.parameters(), lr=.01)
        x = torch.tensor([[3., 4.], [5., 7.]])
        expected = ((x - saved['mean']) / (saved['std'] + 1e-8)).clamp(-5, 5)
        def unexpected_policy(_):
            self.fail('frozen mode must not run normalization policy probes')
        for _ in range(3):
            adapter.begin()
            adapter.observe(x)
            for _ in range(6):
                norm.train()
                normalized = norm(x)
                self.assertTrue(torch.equal(normalized, expected))
                optimizer.zero_grad()
                actor(normalized).square().mean().backward()
                optimizer.step()
            self.assertEqual(adapter.commit(unexpected_policy), {'normalization/update_fraction': 0.})
            self.assertTrue(torch.equal(norm.eval()(x), expected))
        self.assertFalse(torch.equal(actor.weight, initial_weight))
        for key, value in saved.items():
            self.assertTrue(torch.equal(norm.state_dict()[key], value), key)

    def test_frozen_resume_and_invalid_configuration(self):
        restored = RunningNorm(2)
        adapter = build_rollout_normalization(restored, {'update_timing': 'frozen'})
        with self.assertRaisesRegex(ValueError, 'initialized observation statistics'):
            adapter.begin()
        # Runner restores a checkpoint after constructing the normalization adapter.
        restored.load_state_dict(self.norm().state_dict(), strict=True)
        adapter.begin()
        old_count = restored.n.clone()
        restored.train()(torch.ones(4, 2))
        self.assertTrue(torch.equal(restored.n, old_count))
        self.assertFalse(restored.update_on_forward)
        with self.assertRaises(ValueError):
            build_rollout_normalization(None, {'update_timing': 'frozen'})
        for extra in ({'averaging': 'ema'}, {'rate': 0.}, {'mode': 'legacy'}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                build_rollout_normalization(self.norm(), dict(update_timing='frozen', **extra))

    def test_frozen_during_rollout_and_repeated_ppo_forwards(self):
        norm = self.norm()
        adapter = RolloutNormalization(norm)
        state = {k: v.clone() for k, v in norm.state_dict().items()}
        x = torch.tensor([[1., 2.], [3., 4.]])
        adapter.observe(x)
        expected = norm.eval()(x)
        for _ in range(6):
            self.assertTrue(torch.equal(norm.train()(x), expected))
        for key, value in state.items():
            self.assertTrue(torch.equal(norm.state_dict()[key], value))
        metrics = adapter.commit(self.policy(norm))
        self.assertGreater(metrics['normalization/update_fraction'], 0)
        self.assertEqual(int(norm.n), int(state['n']) + len(x))
        self.assertLessEqual(metrics['normalization/policy_kl'], .001)
        self.assertLessEqual(metrics['normalization/max_probe_kl'], .05)

    def test_streaming_unique_observations_and_blended_moments(self):
        norm = self.norm()
        adapter = RolloutNormalization(norm, rate=.01, max_policy_kl=100, max_probe_kl=100)
        x = torch.tensor([[1., 2.], [3., 4.], [8., 2.], [-3., 9.]])
        adapter.observe(x[:1]); adapter.observe(x[1:]); adapter.observe(x[:0])
        self.assertEqual(adapter.count, len(x))
        torch.testing.assert_close(adapter.mean, x.mean(0))
        torch.testing.assert_close(adapter.m2 / adapter.count, x.var(0, unbiased=False))
        result = adapter.commit(self.policy(norm))
        self.assertEqual(result['normalization/update_fraction'], .01)
        torch.testing.assert_close(norm.mean, .01 * x.mean(0))
        torch.testing.assert_close(norm.var, .99 * torch.ones(2) + .01 * x.var(0, unbiased=False) + .0099 * x.mean(0).square())
        self.assertEqual(adapter.count, 0)

    def test_backtrack_and_rollback_on_excessive_policy_drift(self):
        norm = self.norm()
        x = torch.tensor([[1., 2.], [3., 4.]])
        adapter = RolloutNormalization(norm, rate=1., max_backtracks=20)
        adapter.observe(x)
        metrics = adapter.commit(self.policy(norm))
        self.assertGreater(metrics['normalization/update_fraction'], 0)
        self.assertLess(metrics['normalization/update_fraction'], 1.)
        state = {k: v.clone() for k, v in norm.state_dict().items()}
        adapter = RolloutNormalization(norm, rate=1., max_backtracks=0)
        adapter.observe(x * 100)
        self.assertEqual(adapter.commit(self.policy(norm))['normalization/update_fraction'], 0)
        for key, value in state.items():
            self.assertTrue(torch.equal(norm.state_dict()[key], value))

    def test_zero_variance_checkpoint_and_resume(self):
        norm = self.norm()
        norm.var.zero_(); norm.std.zero_()
        x = torch.tensor([[1., -2.], [1., -2.]])
        adapter = RolloutNormalization(norm)
        adapter.observe(x)
        metrics = adapter.commit(self.policy(norm))
        self.assertTrue(torch.isfinite(norm(x)).all())
        self.assertLessEqual(metrics['normalization/policy_kl'], .001)
        restored = self.norm()
        restored.load_state_dict(norm.state_dict(), strict=True)
        resumed = RolloutNormalization(restored)
        adapter.observe(x); resumed.observe(x)
        self.assertEqual(adapter.commit(self.policy(norm)), resumed.commit(self.policy(restored)))
        for key in norm.state_dict():
            self.assertTrue(torch.equal(norm.state_dict()[key], restored.state_dict()[key]))

    def test_cumulative_matches_pooling_all_unique_observations(self):
        prior = torch.tensor([[1., 2.], [3., 6.], [-2., 4.]])
        fresh = torch.tensor([[8., 3.], [5., -4.], [-1., 7.]])
        norm = RunningNorm(2)
        norm.update(prior)
        adapter = build_rollout_normalization(norm, {
            'update_timing': 'after_ppo', 'averaging': 'cumulative'})
        state = {key: value.clone() for key, value in norm.state_dict().items()}
        adapter.observe(fresh[:1]); adapter.observe(fresh[1:])
        for _ in range(6):
            norm.train()(fresh)
        for key, value in state.items():
            self.assertTrue(torch.equal(norm.state_dict()[key], value))
        self.assertEqual(adapter.probes, [])
        result = adapter.commit()  # No policy probes, EMA, or KL guard required.
        pooled = torch.cat([prior, fresh])
        torch.testing.assert_close(norm.mean, pooled.mean(0))
        torch.testing.assert_close(norm.var, pooled.var(0, unbiased=False))
        torch.testing.assert_close(norm.std, pooled.std(0, unbiased=False))
        self.assertEqual(norm.n.item(), len(pooled))
        self.assertEqual(result, {'normalization/update_fraction': .5})
        self.assertEqual(adapter.commit(), {'normalization/update_fraction': 0.})

    def test_cumulative_preserves_large_prior_count_and_small_updates(self):
        norm = self.norm()
        adapter = RolloutNormalization(norm, averaging='cumulative')
        prior_count = norm.n.item()
        x = torch.tensor([[1., 2.], [3., 4.]])
        adapter.observe(x)
        result = adapter.commit()
        rate = len(x) / (prior_count + len(x))
        self.assertEqual(result['normalization/update_fraction'], rate)
        torch.testing.assert_close(norm.mean, rate * x.mean(0), rtol=1e-6, atol=0)
        self.assertGreater(norm.mean.min().item(), 0)
        self.assertEqual(norm.n.item(), prior_count + len(x))

    def test_cumulative_initialization_and_checkpoint_resume(self):
        norm = RunningNorm(2)
        adapter = RolloutNormalization(norm, averaging='cumulative')
        x = torch.tensor([[1., 2.], [3., 4.]])
        adapter.observe(x); adapter.commit()
        restored = RunningNorm(2)
        resumed = RolloutNormalization(restored, averaging='cumulative')
        restored.load_state_dict(norm.state_dict(), strict=True)
        # Loading buffers must not re-enable per-forward updates.
        self.assertFalse(restored.update_on_forward)
        for instance in (adapter, resumed):
            instance.observe(x * 2); instance.commit()
        for key, value in norm.state_dict().items():
            self.assertTrue(torch.equal(restored.state_dict()[key], value))

    def test_new_ema_config_matches_old_rollout_ema_exactly(self):
        cfg = yaml.safe_load((PROJECT/'embodied_pose/cfg/tennis_im_training_2_ft_v2.yaml').read_text())
        settings = cfg['params']['config']['observation_normalization']
        self.assertEqual(settings['update_timing'], 'after_ppo')
        self.assertEqual(settings['averaging'], 'ema')
        old_settings = {key: value for key, value in settings.items()
                        if key not in ('update_timing', 'averaging')}
        old_settings['mode'] = 'rollout_ema'
        old_norm, new_norm = self.norm(), self.norm()
        old = build_rollout_normalization(old_norm, old_settings)
        new = build_rollout_normalization(new_norm, settings)
        for scale in (1., 3., 10.):
            x = torch.tensor([[1., 2.], [3., 4.]]) * scale
            old.observe(x); new.observe(x)
            self.assertEqual(old.commit(self.policy(old_norm)), new.commit(self.policy(new_norm)))
            for key, value in old_norm.state_dict().items():
                self.assertTrue(torch.equal(new_norm.state_dict()[key], value))

    def test_config_separates_timing_and_averaging(self):
        cfg = yaml.safe_load((PROJECT/'embodied_pose/cfg/tennis_im_training_3.yaml').read_text())
        settings = cfg['params']['config']
        self.assertNotIn('pretrained_running_obs_count', settings)
        self.assertEqual(settings['observation_normalization'], {
            'update_timing': 'after_ppo', 'averaging': 'cumulative'})
        self.assertIsNone(build_rollout_normalization(None, {}))
        for invalid in ({'update_timing': 'bad'},
                        {'update_timing': 'forward', 'averaging': 'ema'},
                        {'update_timing': 'after_ppo', 'averaging': 'bad'},
                        {'update_timing': 'after_ppo', 'averaging': 'cumulative', 'rate': .01},
                        {'mode': 'rollout_ema', 'averaging': 'ema'}):
            with self.subTest(config=invalid), self.assertRaises(ValueError):
                build_rollout_normalization(self.norm(), invalid)

    def test_v2_experiment_is_separate_and_preserves_physics(self):
        cfg = PROJECT/'embodied_pose/cfg'
        old = yaml.safe_load((cfg/'tennis_im_training_2_ft.yaml').read_text())
        new = yaml.safe_load((cfg/'tennis_im_training_2_ft_v2.yaml').read_text())
        self.assertEqual(old['sim'], new['sim'])
        for key in old['env']:
            self.assertEqual(old['env'][key], new['env'][key])
        a, b = old['params']['config'], new['params']['config']
        self.assertEqual(a['pretrained_running_obs_count'], 10000)
        self.assertNotIn('observation_normalization', a)
        self.assertNotIn('pretrained_running_obs_count', b)
        self.assertEqual(a['pretrained_model_cp'], b['pretrained_model_cp'])
        self.assertNotEqual(a['name'], b['name'])
        self.assertNotIn('checkpoint_epochs', b)
        self.assertEqual(b['max_epochs'], 800)
        self.assertGreater(b['save_frequency'], 0)


if __name__ == '__main__':
    unittest.main()
