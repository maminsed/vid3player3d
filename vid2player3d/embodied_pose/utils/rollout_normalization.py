"""Freeze observation moments or update them after PPO with cumulative/EMA averaging."""
import math

import torch

from embodied_pose.models.running_norm import RunningNorm


def build_rollout_normalization(normalizer, config, *, multi_gpu=False, is_rnn=False):
    """Separate update timing from averaging; retain old mode aliases."""
    config = dict(config)
    mode = config.pop('mode', None)
    if mode is not None:
        if mode not in ('legacy', 'rollout_ema'):
            raise ValueError('unknown observation_normalization.mode')
        if 'update_timing' in config or 'averaging' in config:
            raise ValueError('use update_timing/averaging or legacy mode, not both')
        config['update_timing'] = 'after_ppo' if mode == 'rollout_ema' else 'forward'
        config['averaging'] = 'ema' if mode == 'rollout_ema' else 'cumulative'
    timing = config.pop('update_timing', 'forward')
    if timing == 'frozen':
        if config:
            raise ValueError('frozen normalization does not use averaging or update settings')
        return FrozenNormalization(normalizer)
    averaging = config.pop('averaging', 'cumulative')
    if timing == 'forward':
        if averaging != 'cumulative' or config:
            raise ValueError('forward normalization supports only legacy cumulative averaging')
        return None
    if timing != 'after_ppo':
        raise ValueError('observation_normalization.update_timing must be forward, after_ppo, or frozen')
    if not isinstance(normalizer, RunningNorm):
        raise ValueError('after_ppo normalization requires use_running_obs and running_obs_type: ours')
    if multi_gpu or is_rnn:
        raise ValueError('after_ppo normalization currently requires single-process, non-RNN PPO')
    if averaging == 'cumulative' and config:
        raise ValueError('cumulative averaging does not use EMA rates or policy-drift limits')
    return RolloutNormalization(normalizer, averaging=averaging, **config)


class FrozenNormalization:
    """Keep applying checkpoint moments without collecting or updating statistics."""

    def __init__(self, normalizer):
        if not isinstance(normalizer, RunningNorm):
            raise ValueError('frozen normalization requires use_running_obs and running_obs_type: ours')
        # Resume restores buffers after agent construction; validate at epoch start.
        self.normalizer = normalizer
        normalizer.update_on_forward = False

    def begin(self):
        if self.normalizer.n.item() <= 0:
            raise ValueError('frozen normalization requires initialized observation statistics from a checkpoint')

    def observe(self, observations):
        pass

    def commit(self, policy=None):
        return {'normalization/update_fraction': 0.}


class RolloutNormalization:
    def __init__(self, normalizer, rate=0.01, max_policy_kl=0.001,
                 max_probe_kl=0.05, probe_envs_per_step=64, max_backtracks=12,
                 averaging='ema'):
        if averaging not in ('cumulative', 'ema'):
            raise ValueError('observation_normalization.averaging must be cumulative or ema')
        if not 0 < rate <= 1:
            raise ValueError('rollout normalization rate must be in (0, 1]')
        if not all(math.isfinite(x) and x > 0 for x in (max_policy_kl, max_probe_kl)):
            raise ValueError('rollout normalization KL limits must be finite and positive')
        if probe_envs_per_step < 1 or max_backtracks < 0:
            raise ValueError('invalid rollout normalization probe/backtrack settings')
        self.normalizer = normalizer
        self.averaging = averaging
        self.rate = rate
        self.max_policy_kl = max_policy_kl
        self.max_probe_kl = max_probe_kl
        self.probe_envs_per_step = int(probe_envs_per_step)
        self.max_backtracks = int(max_backtracks)
        normalizer.update_on_forward = False
        self.begin()

    def begin(self):
        self.count = 0
        self.mean = self.m2 = None
        self.probes = []

    @torch.no_grad()
    def observe(self, observations):
        """Called only for action inputs, excluding already finished environments."""
        x = observations.detach()
        size = x.shape[0]
        if not size:
            return
        var, mean = torch.var_mean(x, dim=0, unbiased=False)
        if self.count == 0:
            self.mean, self.m2 = mean, var * size
        else:
            delta = mean - self.mean
            total = self.count + size
            self.m2 += var * size + delta.square() * (self.count * size / total)
            self.mean += delta * (size / total)
        self.count += size
        if self.averaging == 'cumulative':
            return
        # Evenly sample environments at every timestep, retaining only a small
        # probe instead of a second full [env, time, observation] buffer.
        indices = torch.linspace(0, size - 1, min(size, self.probe_envs_per_step),
                                 device=x.device).long()
        self.probes.append(x[indices].clone())

    @torch.no_grad()
    def commit(self, policy=None):
        """Commit unique rollout moments once after PPO.

        Cumulative averaging pools counts without evaluating the policy. EMA
        uses policy(x), returning Gaussian means and log standard deviations,
        to backtrack the blend until average and worst probe KL pass. Compare
        the same post-PPO weights; candidates never consume random numbers.
        """
        if self.averaging == 'cumulative':
            return self._commit_cumulative()
        metrics = {'normalization/update_fraction': 0.,
                   'normalization/policy_kl': 0.,
                   'normalization/max_probe_kl': 0.}
        if not self.count:
            return metrics
        norm = self.normalizer
        if norm.n.item() <= 0:
            raise ValueError('rollout_ema requires initialized observation statistics from a checkpoint')
        old_mean, old_var, old_std = [v.clone() for v in (norm.mean, norm.var, norm.std)]
        probes = torch.cat(self.probes)
        old_mu, old_logstd = policy(probes)
        batch_var = self.m2 / self.count
        rate = self.rate
        accepted = False
        try:
            for _ in range(self.max_backtracks + 1):
                norm.mean.copy_(torch.lerp(old_mean, self.mean, rate))
                norm.var.copy_((1 - rate) * old_var + rate * batch_var +
                               rate * (1 - rate) * (self.mean - old_mean).square())
                norm.std.copy_(norm.var.clamp_min(0).sqrt())
                mu, logstd = policy(probes)
                # Exact diagonal Gaussian KL, without rl_games' epsilon bias.
                kl = (logstd - old_logstd + 0.5 * (
                    torch.exp(2 * (old_logstd - logstd)) +
                    (old_mu - mu).square() * torch.exp(-2 * logstd) - 1)).sum(-1).clamp_min(0)
                mean_kl, max_kl = kl.mean().item(), kl.max().item()
                if (math.isfinite(mean_kl) and math.isfinite(max_kl) and
                        mean_kl <= self.max_policy_kl and max_kl <= self.max_probe_kl):
                    accepted = True
                    # In this EMA mode n records seen observations; it does not
                    # weight future blends. Preserve the checkpoint's prior n.
                    norm.n.add_(self.count)
                    metrics = {'normalization/update_fraction': rate,
                               'normalization/policy_kl': mean_kl,
                               'normalization/max_probe_kl': max_kl}
                    break
                rate *= 0.5
        finally:
            if not accepted:
                norm.mean.copy_(old_mean)
                norm.var.copy_(old_var)
                norm.std.copy_(old_std)
            self.begin()
        return metrics

    @torch.no_grad()
    def _commit_cumulative(self):
        """Pool new unique observations with the checkpoint's full prior count.

        Compute the new fraction directly rather than 1 - float32(old_weight),
        which can round to zero for large inherited counts.
        """
        if not self.count:
            return {'normalization/update_fraction': 0.}
        norm = self.normalizer
        rate = self.count / (norm.n.item() + self.count)
        delta = self.mean - norm.mean
        norm.var.copy_((1 - rate) * norm.var + rate * (self.m2 / self.count) +
                       rate * (1 - rate) * delta.square())
        norm.mean.lerp_(self.mean, rate)
        norm.std.copy_(norm.var.clamp_min(0).sqrt())
        norm.n.add_(self.count)
        self.begin()
        return {'normalization/update_fraction': rate}
