"""CPU validation protocol and artifact coverage without requiring IsaacGym."""
import ast
from collections import Counter
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from vid2player.utils.controller_validation import (
    configure_validation_args, select_validation_balls, prepare_validation,
    rollout_shot, rollout_batch, aggregate, validate_controller, _reset_slots)


def ball_data(path, count=90):
    data = np.zeros((count, 307), dtype=np.float32)
    for i in range(count):
        trajectory = np.zeros((100, 3), dtype=np.float32)
        trajectory[:, 0] = [-2, 0, 2][i % 3] + .001*(i//9)
        trajectory[:, 1] = np.linspace(13, -15, 100)
        trajectory[:, 2] = [.8, 1., 1.2][(i//3) % 3]
        data[i, :7] = [0, 13, 1, 0, -15, 1, 5]
        data[i, 7:] = trajectory.ravel()
    np.save(path, data)
    return data


def fake_player(contact=True, landing=True, terminate=False, num_envs=1, crossing_height=1.5):
    n = num_envs
    physics = NS(_ball_physics=NS(radius=.0335), dt=1/30, _ball_generator=NS(sample_idx=torch.zeros(n, dtype=torch.long)),
                 _has_racket_ball_contact=torch.zeros(n, dtype=torch.bool),
                 _has_bounce_now=torch.zeros(n, dtype=torch.bool), _bounce_pos=torch.zeros(n, 3),
                 _rigid_body_pos=torch.zeros(n, 24, 3))
    task = NS(device='cpu', num_envs=n, _physics_player=NS(task=physics),
              _mvae_player=NS(_init_data=torch.arange(n, dtype=torch.float).reshape(n, 1, 1)),
              cfg_v2p={'court_min': [-5, -16], 'court_max': [5, -10],
                       'reward_weights': {'pos': 2.}, 'aux_loss_specs': {'dof_res': .01}},
              _reset_reaction_buf=torch.zeros(n, dtype=torch.bool),
              _reset_recovery_buf=torch.zeros(n, dtype=torch.bool),
              _tar_time_total=torch.zeros(n), _target_bounce_pos=torch.zeros(n, 3),
              _ball_pos=torch.tensor([[0., -13., 1.]]).repeat(n, 1),
              _racket_pos=torch.tensor([[0., -13., 1.]]).repeat(n, 1),
              _root_pos=torch.tensor([[0., -13., 1.]]).repeat(n, 1),
              _ball_vel=torch.zeros(n, 3), _est_bounce_valid=torch.ones(n, dtype=torch.bool),
              _est_bounce_in=torch.ones(n, dtype=torch.bool),
              obs_buf=torch.zeros(n, 1), _compute_observations=lambda: None,
              _num_mvae_action=2, _num_res_dof_action=1)
    resets, launches, seeds = [], [], []
    counters = torch.zeros(n, dtype=torch.long)
    def reset(ids):
        resets.append(ids.tolist())
        for i in ids.tolist():
            launches.append(int(physics._ball_generator.sample_idx[i]))
        counters[ids] = 0
        physics._has_racket_ball_contact[ids] = False
        return {'obs': task.obs_buf}
    def step(env, action):
        counters[:] += 1
        physics._has_racket_ball_contact[:] = contact & (counters >= 2)
        physics._has_racket_ball_contact_now = contact & (counters == 2)
        physics._has_bounce_now[:] = (counters == 1) | ((counters == 4) & landing)
        task._ball_pos[:, 1] = counters.float() - 2.5
        task._ball_pos[:, 2] = crossing_height
        physics._bounce_pos[:] = torch.tensor([0., 10., 0.])
        physics._bounce_pos[counters <= 2] = torch.tensor([0., -10., 0.])
        task._reset_recovery_buf[:] = counters == 2
        return {'obs': task.obs_buf}, torch.full((n,), .2), torch.full((n,), terminate), {
            'sub_rewards': torch.full((n, 1), .1), 'sub_rewards_names': 'pos_reward'}
    player = NS(task=task, device='cpu', model=torch.nn.Linear(1, 1), normalize_input=False,
                is_rnn=True, init_rnn=lambda: seeds.append(True), config={'bounds_loss_coef': 10.},
                env=object(), env_reset=reset, get_batch_size=lambda *a: n,
                obs_to_torch=lambda obs: {'obs': obs},
                get_action=lambda *a, **k: torch.tensor([[1.1, 0., .2]]).repeat(n, 1), env_step=step)
    return player, resets, launches, seeds


class ValidationTests(unittest.TestCase):
    def test_full_pool_sampling_and_percentiles(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/'balls.npy'
            data = ball_data(source, count=10000)
            # A continuous distribution makes fixed old heights fail this check.
            data[:, 7:].reshape(-1, 100, 3)[:, :, 2] = np.linspace(.2, 2., len(data))[:, None]
            data[0, 7:] = np.nan
            data[1, 7:].reshape(100, 3)[:, 1] = 13  # never reaches baseline
            np.save(source, data)
            rows, cases = select_validation_balls(source, 3, 100, 1, 123)
            self.assertEqual(Counter(c['group'] for c in cases), {'random': 100, 'quartile': 27, 'tail': 6})
            random = cases[:100]
            expected = np.random.default_rng(123).choice(np.arange(2, 10000), 100, replace=False)
            np.testing.assert_array_equal([c['source_row'] for c in random], expected)
            self.assertEqual(sorted(Counter(c['target'] for c in random).values()), [33, 33, 34])
            candidate_rows = set(np.linspace(0, 9999, 8192, dtype=int))
            self.assertTrue(any(c['source_row'] not in candidate_rows for c in random))
            self.assertEqual(len({c['source_row'] for c in cases[100:]}), 33)
            for case in cases[100:]:
                expected_z = np.quantile(np.linspace(.2, 2., 10000, dtype=np.float32)[2:],
                                         case['requested_height_quantile'])
                self.assertAlmostEqual(case['requested_intercept_xz_m'][1], expected_z, places=6)
            np.testing.assert_array_equal(rows, data[[c['source_row'] for c in cases]])
            self.assertEqual(cases, select_validation_balls(source, 3, 100, 1, 123)[1])
            self.assertNotEqual([c['source_row'] for c in random],
                                [c['source_row'] for c in select_validation_balls(source, 3, 100, 1, 124)[1][:100]])
            # Increasing diagnostics must not perturb the headline random sample.
            self.assertEqual(random, select_validation_balls(source, 4, 100, 0, 123)[1][:100])
            with self.assertRaises(ValueError):
                select_validation_balls(source, 1, 10000)

    def test_disabled_optional_groups_and_invalid_arguments(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root/'balls.npy'
            ball_data(source)
            rows, cases = select_validation_balls(source, 1, 0, 0)
            self.assertEqual(len(rows), 9)
            self.assertTrue(all(c['group'] == 'quartile' for c in cases))
            self.assertIsNone(aggregate([])['contact_rate'])
            self.assertIsNone(aggregate([])['mean_landing_error_m'])
            json.dumps(aggregate([]), allow_nan=False)
            for field in ('validation_random_shots', 'validation_tail_shots_per_preset', 'validation_sample_seed'):
                args = self.args(root)
                setattr(args, field, -1)
                with self.assertRaises(ValueError):
                    configure_validation_args(args)

    def test_quartile_only_artifacts_without_landings(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args = self.args(root)
            args.validation_random_shots = args.validation_tail_shots_per_preset = 0
            source = root/'balls.npy'
            ball_data(source)
            player, _, _, _ = fake_player(contact=False, num_envs=4)
            args.validation_num_envs = 4
            torch.save({'model': player.model.state_dict()}, args.eval_checkpoint)
            configure_validation_args(args)
            cfg = {'name': 'PhysicsMVAEController', 'env': {'episodeLength': 10,
                   'vid2player': {'ball_traj_file': str(source)}}}
            evaluation = prepare_validation(args, cfg, {'params': {'config': {}}})
            with patch.dict(sys.modules, {'vid2player.utils.config': NS(set_seed=lambda *a: None)}):
                validate_controller(player, args, evaluation)
            values = json.loads((evaluation[0]/'values.json').read_text())
            self.assertEqual(values['summary']['total_attempts'], 27)
            self.assertIsNone(values['summary']['overall']['contact_rate'])
            self.assertEqual(values['summary']['by_group']['quartile']['contact_rate'], 0)
            self.assertIsNone(values['summary']['by_group']['quartile']['mean_landing_error_m'])
            self.assertTrue((evaluation[0]/'metrics.png').is_file())

    def test_cpu_cli_without_pipeline_overrides(self):
        path = Path(__file__).resolve().parents[1]/'utils/config.py'
        node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'get_args')
        parsed = NS(resume_id=None, validation=True, eval_controller=False, rl_device='cpu',
                    sim_device_type='cuda', use_gpu_pipeline=True, use_gpu=True,
                    test=False, play=False, compute_device_id=0)
        definitions = {}
        def parse_arguments(**kwargs):
            definitions.update({p['name']: p for p in kwargs['custom_parameters']})
            return parsed
        namespace = {'gymutil': NS(parse_arguments=parse_arguments)}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        args = namespace['get_args']()
        self.assertEqual(args.device, 'cpu')
        self.assertEqual(args.sim_device, 'cpu')
        self.assertFalse(args.use_gpu or args.use_gpu_pipeline)
        self.assertEqual(definitions['--eval_ball']['default'], 'center_mid')
        self.assertEqual(definitions['--validation_random_shots']['default'], 100)
        self.assertEqual(definitions['--validation_shots_per_preset']['default'], 3)
        self.assertEqual(definitions['--validation_tail_shots_per_preset']['default'], 1)

    def args(self, root):
        checkpoint = root/'model.pth'
        checkpoint.touch()
        return NS(eval_controller=False, horovod=False, validation_shots_per_preset=1, validation_num_envs=1,
                  validation_random_shots=7, validation_tail_shots_per_preset=1, validation_sample_seed=123,
                  eval_checkpoint=str(checkpoint), eval_steps=5, eval_ball='center_low',
                  eval_target='center', eval_ball_x=None, eval_ball_height=None, seed=None,
                  rl_device='cpu', use_gpu=True, use_gpu_pipeline=True, cfg='test',
                  eval_output=str(root/'validation'))

    def test_selection_and_preparation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root/'balls.npy'
            data = ball_data(source)
            rows, cases = select_validation_balls(source, 5)
            self.assertEqual(len(rows), 45)
            self.assertEqual(len({c['source_row'] for c in cases}), 45)
            np.testing.assert_array_equal(rows, data[[c['source_row'] for c in cases]])
            np.testing.assert_array_equal(rows, select_validation_balls(source, 5)[0])
            with self.assertRaises(ValueError):
                select_validation_balls(source, 11)
            args = self.args(root)
            configure_validation_args(args)
            self.assertFalse(args.use_gpu or args.use_gpu_pipeline or args.train)
            self.assertEqual(args.seed, 123)
            cfg = {'name': 'MVAEControllerVis', 'env': {'episodeLength': 2,
                   'enableEarlyTermination': True, 'vid2player': {'ball_traj_file': str(source)}}}
            train = {'params': {'config': {}}}
            output, suite, rows, temporary = prepare_validation(args, cfg, train)
            try:
                self.assertEqual(len(suite), 52)
                self.assertEqual([c['seed'] for c in suite[7:10]], [130]*3)
                self.assertEqual(len({(c['ball_index'], c['target']) for c in suite}), 52)
                self.assertFalse(cfg['env']['enableEarlyTermination'])
                self.assertEqual(cfg['env']['episodeLength'], 7)
                self.assertEqual(cfg['name'], 'PhysicsMVAEController')
                self.assertTrue(Path(temporary.name, 'launches.npy').is_file())
                json.loads((output/'validation_config.json').read_text())
                with self.assertRaises(FileExistsError):
                    prepare_validation(args, cfg, train)
            finally:
                temporary.cleanup()
            args.rl_device = 'cuda:0'
            args.use_gpu = args.use_gpu_pipeline = True
            configure_validation_args(args)
            self.assertTrue(args.use_gpu and args.use_gpu_pipeline)

    def run_shot(self, **kwargs):
        player, resets, launches, rnn = fake_player(**kwargs)
        case = {'ball_index': 4, 'seed': 123, 'target_xyz_m': [0., 10., 0.]}
        with patch.dict(sys.modules, {'vid2player.utils.config': NS(set_seed=lambda *a: None)}):
            shot = rollout_shot(player, NS(eval_steps=4), case)
        self.assertEqual(launches, [4])
        self.assertEqual(resets[0], [0])
        self.assertTrue(all(ids == [] for ids in resets[1:]))
        self.assertEqual(rnn, [True])
        return shot

    def test_first_post_contact_landing_and_losses(self):
        shot = self.run_shot()
        self.assertEqual(shot['contact_step'], 2)
        self.assertEqual(shot['landing_xyz_m'], [0., 10., 0.])
        self.assertEqual(shot['landing_error_m'], 0)
        self.assertTrue(shot['return_in'])
        self.assertEqual(shot['end_reason'], 'landing_observed')
        self.assertEqual(len(shot['steps']), 4)
        row = shot['steps'][0]
        self.assertAlmostEqual(row['weighted_reward_components']['pos_reward'], .2)
        self.assertAlmostEqual(row['weighted_aux_dof_res_loss'], .0004)
        self.assertAlmostEqual(row['weighted_bounds_loss'], .1, places=6)

    def test_in_bounds_landing_requires_clearance_including_ball_radius(self):
        shot = self.run_shot(crossing_height=1.09)
        self.assertEqual(shot['landing_xyz_m'], [0., 10., 0.])
        self.assertFalse(shot['return_in'])
        self.assertFalse(shot['unresolved'])
        self.assertEqual(aggregate([shot])['return_in_rate'], 0.)

    def test_validation_uses_existing_training_outcome_per_slot(self):
        player, _, _, _ = fake_player(num_envs=2)
        player.task._return_curriculum = NS(in_court=torch.tensor([False, True]))
        cases = [{'ball_index': i, 'seed': i, 'target_xyz_m': [0., 10., 0.]} for i in range(2)]
        with patch.dict(sys.modules, {'vid2player.utils.config': NS(set_seed=lambda *a: None)}):
            shots = rollout_batch(player, NS(eval_steps=4), cases)
        self.assertEqual([s['return_in'] for s in shots], [False, True])

    def test_missing_landings_are_not_estimated_successes(self):
        missing = self.run_shot(landing=False)
        missed = self.run_shot(contact=False)
        terminated = self.run_shot(terminate=True)
        self.assertTrue(missing['unresolved'])
        self.assertFalse(missed['unresolved'])
        self.assertIsNone(missing['landing_error_m'])
        self.assertIsNone(missed['landing_xyz_m'])
        self.assertEqual(terminated['end_reason'], 'episode_termination')
        stats = aggregate([missing, missed, self.run_shot()])
        self.assertAlmostEqual(stats['return_in_rate'], 1/3)
        self.assertAlmostEqual(stats['contact_rate'], 2/3)
        self.assertEqual(stats['mean_landing_error_m'], 0)
        self.assertEqual(stats['unresolved'], 1)

    def test_complete_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            args = self.args(root)
            args.validation_shots_per_preset = 3
            args.validation_random_shots = 100
            args.validation_num_envs = 4
            player, _, launches, rnn = fake_player(num_envs=4)
            original_step = player.env_step
            def step(env, action):
                result = original_step(env, action)
                physics = player.task._physics_player.task
                physics._has_racket_ball_contact[physics._ball_generator.sample_idx < 100] = False
                return result
            player.env_step = step
            player.normalize_input = True
            player.running_mean_std = torch.nn.Linear(1, 1)
            normalization = player.running_mean_std.state_dict()
            torch.save({'model': player.model.state_dict(), 'running_mean_std': normalization}, args.eval_checkpoint)
            source = root/'balls.npy'
            ball_data(source, count=200)
            configure_validation_args(args)
            cfg = {'name': 'PhysicsMVAEController', 'env': {'episodeLength': 600,
                   'vid2player': {'ball_traj_file': str(source)}}}
            evaluation = prepare_validation(args, cfg, {'params': {'config': {}}})
            with patch.dict(sys.modules, {'vid2player.utils.config': NS(set_seed=lambda *a: None)}):
                validate_controller(player, args, evaluation)
            output = evaluation[0]
            self.assertEqual({p.name for p in output.iterdir()},
                             {'validation_config.json', 'metrics.png', 'values.json'})
            values = json.loads((output/'values.json').read_text())
            self.assertEqual(values['summary']['overall']['shots'], 100)
            self.assertEqual(values['summary']['overall_group'], 'random')
            self.assertEqual(values['summary']['total_attempts'], 199)
            self.assertEqual(values['summary']['overall']['contact_rate'], 0)
            self.assertEqual(values['summary']['by_group']['quartile']['contact_rate'], 1)
            self.assertEqual(values['summary']['by_group']['tail']['shots'], 18)
            self.assertEqual(values['summary']['by_preset_target']['left_mid']['center']['shots'], 3)
            self.assertEqual(len(launches), 200)  # last batch has one ignored slot
            self.assertEqual(launches[100:106], [100, 100, 100, 101, 101, 101])
            self.assertEqual(len(rnn), 50)
            self.assertEqual(len(values['shots']), 199)
            self.assertEqual([s['case']['target'] for s in values['shots'][100:103]], ['left', 'center', 'right'])
            config = json.loads((output/'validation_config.json').read_text())
            self.assertEqual(config['execution']['num_envs'], 4)
            self.assertEqual(config['execution']['batches'], 50)
            self.assertEqual(config['execution']['protocol_version'], 4)
            self.assertEqual(config['sampling']['random_shots'], 100)
            self.assertFalse(Path(evaluation[3].name).exists())
            with Image.open(output/'metrics.png') as plot:
                self.assertEqual(plot.size, (2400, 1950))

    def test_nonfinite_action_stops_before_simulation(self):
        player, resets, launches, _ = fake_player()
        player.get_action = lambda *a, **k: torch.full((1, 3), float('nan'))
        with patch.dict(sys.modules, {'vid2player.utils.config': NS(set_seed=lambda *a: None)}):
            shot = rollout_shot(player, NS(eval_steps=4),
                                {'ball_index': 0, 'seed': 123, 'target_xyz_m': [0., 10., 0.]})
        self.assertEqual(shot['end_reason'], 'nonfinite_action')
        self.assertEqual(shot['steps'], [])
        self.assertIsNone(shot['min_ball_racket_distance_m'])
        self.assertEqual(aggregate([shot])['contact_rate'], 0)
        json.dumps(shot, allow_nan=False)

    def test_parallel_slots_finish_independently(self):
        player, resets, launches, _ = fake_player(num_envs=4)
        original_step = player.env_step
        actions = []
        def step(env, action):
            actions.append(action.clone())
            obs, rewards, dones, info = original_step(env, action)
            dones[0] = True
            player.task._physics_player.task._has_racket_ball_contact[2] = False
            return obs, rewards, dones, info
        player.env_step = step
        means = torch.tensor([[1.1, 0., .2]]).repeat(4, 1)
        means[3] = float('nan')
        player.get_action = lambda *a, **k: means
        cases = [{'ball_index': i+1, 'seed': 123+i, 'target_xyz_m': [float(i), 10., 0.]} for i in range(4)]
        with patch.dict(sys.modules, {'vid2player.utils.config': NS(set_seed=lambda *a: None)}):
            shots = rollout_batch(player, NS(eval_steps=4), cases)
        self.assertEqual(len(actions), 4)  # four environments share four physics calls
        self.assertEqual([len(s['steps']) for s in shots], [1, 4, 4, 0])
        self.assertEqual([s['end_reason'] for s in shots],
                         ['episode_termination', 'landing_observed', 'step_limit', 'nonfinite_action'])
        self.assertEqual(shots[1]['landing_error_m'], 1.)
        self.assertIsNone(shots[2]['contact_step'])
        self.assertEqual(launches[:4], [1, 2, 3, 4])
        np.testing.assert_array_equal(player.task._target_bounce_pos[1:3].numpy(), [[1., 10., 0.], [2., 10., 0.]])
        self.assertTrue(all(torch.equal(a[[0, 3]], torch.zeros(2, 3)) for a in actions[1:]))
        self.assertTrue(torch.equal(player.task._mvae_player._init_data, torch.zeros(4, 1, 1)))

    def test_auto_concurrency_and_cap(self):
        with tempfile.TemporaryDirectory() as d:
            args = self.args(Path(d))
            args.validation_num_envs = 0
            configure_validation_args(args)
            self.assertEqual(args.num_envs, 8)
            args.rl_device = 'cuda:0'
            args.validation_shots_per_preset = 5
            configure_validation_args(args)
            self.assertEqual(args.num_envs, 90)
            args.validation_num_envs = 32
            configure_validation_args(args)
            self.assertEqual(args.num_envs, 32)
            args.validation_shots_per_preset = 1
            configure_validation_args(args)
            self.assertEqual(args.num_envs, 32)
            args.validation_num_envs = -1
            with self.assertRaises(ValueError):
                configure_validation_args(args)

    def test_deterministic_metrics_match_sequential_rollouts(self):
        cases = [{'ball_index': i, 'seed': 123+i, 'target_xyz_m': [float(i), 10., 0.]} for i in range(3)]
        parallel, _, _, _ = fake_player(num_envs=3)
        sequential, _, _, _ = fake_player()
        with patch.dict(sys.modules, {'vid2player.utils.config': NS(set_seed=lambda *a: None)}):
            expected = [rollout_shot(sequential, NS(eval_steps=4), case) for case in cases]
            actual = rollout_batch(parallel, NS(eval_steps=4), cases)
        self.assertEqual(actual, expected)

    def test_gpu_deferred_reset_updates_every_slot(self):
        # Emulate GPU setters: each reset replaces the pending actor-index
        # list, which is applied only on the next simulate call. A CPU fake
        # applying resets immediately cannot catch repeated setter calls.
        player, resets, launches, _ = fake_player(num_envs=4)
        original_reset, original_step = player.env_reset, player.env_step
        pending = []
        simulated = False
        def reset(ids):
            if len(ids):
                pending[:] = ids.tolist()
            return original_reset(ids)
        def step(env, action):
            nonlocal simulated
            if not simulated:
                self.assertEqual(pending, [0, 1, 2, 3])
                simulated = True
            return original_step(env, action)
        player.env_reset, player.env_step = reset, step
        cases = [{'ball_index': i+1, 'seed': 123+i, 'target_xyz_m': [0., 10., 0.]}
                 for i in range(3)]
        with patch.dict(sys.modules, {'vid2player.utils.config': NS(set_seed=lambda *a: None)}):
            shots = rollout_batch(player, NS(eval_steps=4), cases)
        self.assertTrue(simulated)
        self.assertEqual(resets[0], [0, 1, 2, 3])
        self.assertEqual(launches, [1, 2, 3, 3])
        self.assertEqual(len(shots), 3)
        self.assertTrue(all(s['return_in'] for s in shots))

    def test_parking_reset_defers_other_slots_recovery(self):
        player, _, _, _ = fake_player(num_envs=3)
        player.task._reset_recovery_buf[:] = True
        original = player.env_reset
        during_reset = []
        def reset(ids):
            during_reset.append(player.task._reset_recovery_buf.clone())
            return original(ids)
        player.env_reset = reset
        _reset_slots(player, torch.tensor([1]), [2])
        self.assertEqual(during_reset[0].tolist(), [False, False, False])
        self.assertEqual(player.task._reset_recovery_buf.tolist(), [True, False, True])


if __name__ == '__main__':
    unittest.main()
