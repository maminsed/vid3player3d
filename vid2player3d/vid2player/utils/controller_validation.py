"""Repeatable high-level policy validation, with bounded CPU-side reporting."""
import json
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from vid2player.utils.controller_evaluation import (
    BALL_PRESETS, TAIL_PRESETS, RETURN_TARGETS, load_ball_intercepts, configure_eval_args, _cpu, _number)


def configure_validation_args(args):
    if args.eval_controller:
        raise ValueError('Choose either --validation or --eval_controller.')
    if args.horovod:
        raise ValueError('--validation runs on one device; omit --horovod.')
    args.validation_random_shots = getattr(args, 'validation_random_shots', 100)
    args.validation_tail_shots_per_preset = getattr(args, 'validation_tail_shots_per_preset', 1)
    args.validation_sample_seed = getattr(args, 'validation_sample_seed', 123)
    if args.validation_random_shots < 0 or args.validation_tail_shots_per_preset < 0:
        raise ValueError('Random and tail shot counts must be nonnegative.')
    if args.validation_sample_seed < 0:
        raise ValueError('--validation_sample_seed must be nonnegative.')
    if args.validation_shots_per_preset < 1:
        raise ValueError('--validation_shots_per_preset must be positive.')
    if args.validation_num_envs < 0:
        raise ValueError('--validation_num_envs must be nonnegative (0 means automatic).')
    if args.eval_ball_x is not None or args.eval_ball_height is not None:
        raise ValueError('--validation uses its complete suite; omit single-ball overrides.')
    # Validation is a headless suite even when the single-ball evaluator opens
    # a viewer by default.
    args.headless = True
    configure_eval_args(args)
    limit = args.validation_num_envs or (8 if args.rl_device == 'cpu' else 90)
    args.num_envs = min(limit, args.validation_random_shots + 27*args.validation_shots_per_preset +
                        18*args.validation_tail_shots_per_preset)
    if args.seed < 0:
        raise ValueError('--validation requires a nonnegative seed.')
    # IsaacGym defaults to GPU PhysX even with a CPU policy unless overridden.
    if args.rl_device == 'cpu':
        args.use_gpu = args.use_gpu_pipeline = False
        args.device = args.sim_device_type = args.sim_device = 'cpu'
        args.compute_device_id = args.device_id = 0


def select_validation_balls(filename, count, random_count=0, tail_count=0, sample_seed=123):
    """Fixed uniform sample plus distinct nearest rows for percentile diagnostics.

    The random sample is drawn independently from the full eligible pool, before
    selecting diagnostics. It may overlap diagnostics: excluding their rows would
    bias the random benchmark. Each random incoming row occurs only once there.
    """
    if count < 1 or random_count < 0 or tail_count < 0 or sample_seed < 0:
        raise ValueError('Invalid validation counts or sample seed.')
    data, intercepts, valid = load_ball_intercepts(filename)
    eligible = np.flatnonzero(valid)
    if random_count > len(eligible):
        raise ValueError('Not enough distinct eligible trajectories for the random sample.')
    rng = np.random.default_rng(sample_seed)
    selected_random = rng.choice(eligible, size=random_count, replace=False)
    targets = np.resize(np.array(list(RETURN_TARGETS)), random_count)
    rng.shuffle(targets)
    rows, cases = [], []
    for selected, target in zip(selected_random, targets):
        rows.append(np.asarray(data[selected]).copy())
        cases.append({'group': 'random', 'preset': 'random', 'source_row': int(selected),
                      'target': str(target), 'preview_intercept_xyz_m': intercepts[selected].tolist()})

    indices = np.linspace(0, len(data)-1, min(len(data), 8192), dtype=int)
    needed = len(BALL_PRESETS)*count + len(TAIL_PRESETS)*tail_count
    if valid[indices].sum() < needed:
        raise ValueError('Not enough distinct finite baseline-reaching trajectories for diagnostics.')
    quantiles = (.05, .25, .5, .75, .95)
    heights = dict(zip(quantiles, np.quantile(intercepts[valid, 2], quantiles)))
    points = intercepts[indices]
    used = set()
    for group, presets, n in [('quartile', BALL_PRESETS, count), ('tail', TAIL_PRESETS, tail_count)]:
        for preset, (x, quantile) in presets.items():
            if not n:
                continue
            z = float(heights[quantile])
            scores = (points[:, 0]-x)**2 + 4*(points[:, 2]-z)**2
            scores[~valid[indices]] = np.inf
            chosen = 0
            for candidate in np.argsort(scores, kind='stable'):
                selected = int(indices[candidate])
                if selected in used or not np.isfinite(scores[candidate]):
                    continue
                used.add(selected)
                rows.append(np.asarray(data[selected]).copy())
                cases.append({'group': group, 'preset': preset, 'source_row': selected,
                              'requested_height_quantile': quantile,
                              'requested_intercept_xz_m': [x, z],
                              'preview_intercept_xyz_m': intercepts[selected].tolist(),
                              'selection_distance': float(scores[candidate])})
                chosen += 1
                if chosen == n:
                    break
    return np.stack(rows), cases


def prepare_validation(args, cfg, cfg_train):
    if cfg['name'] not in ('MVAEControllerVis', 'PhysicsMVAEController') or cfg['env']['vid2player'].get('dual_mode'):
        raise ValueError('--validation supports single-player PhysicsMVAEController configs.')
    task = cfg['env']['vid2player']
    if task.get('return_curriculum', {}).get('forward_direction_enabled'):
        from vid2player.utils.controller_evaluation import resolve_evaluation_rewards
        resolve_evaluation_rewards(args.eval_checkpoint, cfg, cfg_train)
    source = str(Path(task['ball_traj_file']).resolve())
    rows, balls = select_validation_balls(
        source, args.validation_shots_per_preset, getattr(args, 'validation_random_shots', 100),
        getattr(args, 'validation_tail_shots_per_preset', 1), getattr(args, 'validation_sample_seed', 123))
    output = Path(args.eval_output or ('out/controller_validation/' + getattr(args, 'cfg_name', args.cfg) + '_' +
                  Path(args.eval_checkpoint).stem + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    output.mkdir(parents=True, exist_ok=False)
    temporary = tempfile.TemporaryDirectory(prefix='controller_validation_')
    ball_file = Path(temporary.name)/'launches.npy'
    np.save(ball_file, rows)
    cfg['name'] = 'PhysicsMVAEController'
    cfg['env']['is_train'] = False
    cfg['env']['numEnvs'] = args.num_envs
    cfg_train['params']['config']['num_actors'] = args.num_envs
    # Permit measured outgoing flights even when training terminates on estimates.
    cfg['env']['enableEarlyTermination'] = False
    cfg['env']['episodeLength'] = max(cfg['env']['episodeLength'], args.eval_steps+2)
    task['test_mode'] = 'fixed_evaluation'
    task['ball_traj_file_test'] = str(ball_file)
    cfg['env'].pop('ball_traj_file_test', None)
    cfg_train['params']['config']['pretrained_model_cp'] = None
    cfg_train['params']['config']['device_name'] = args.rl_device
    cfg_train['params']['load_checkpoint'] = False
    cfg_train['params']['config']['load_checkpoint'] = False
    suite = [dict(ball, ball_index=i, target=target, target_xyz_m=list(RETURN_TARGETS[target]), seed=args.seed+i)
             for i, ball in enumerate(balls)
             for target in ([ball['target']] if ball.get('group') == 'random' else RETURN_TARGETS)]
    metadata = {'checkpoint': str(Path(args.eval_checkpoint).resolve()), 'arguments': vars(args),
                'source_file': source, 'suite': suite, 'config': cfg, 'training_config': cfg_train,
                'execution': {'protocol_version': 4,
                              'num_envs': args.num_envs, 'batches': (len(suite)+args.num_envs-1)//args.num_envs,
                              'method': 'Batched IsaacGym physics and policy inference; completed slots are excluded from metrics.'},
                'sampling': {'sample_seed': getattr(args, 'validation_sample_seed', 123),
                             'random_shots': sum(c.get('group') == 'random' for c in suite),
                             'quartile_shots': sum(c.get('group') == 'quartile' for c in suite),
                             'tail_shots': sum(c.get('group') == 'tail' for c in suite),
                             'height_definition': 'Full eligible training-pool quantiles of preview Z nearest Y=-13 m.',
                             'random_selection': 'Uniform without replacement over all finite baseline-reaching rows; '
                                                 'one balanced fixed return target per row. Independent of rollout seed. '
                                                 'May overlap diagnostic rows; never exclude diagnostics from random sampling.'},
                'protocol': 'Uniform random rows from the full eligible pool; percentile diagnostics from at most 8192 evenly spaced rows; '
                            'one combined actor reset per batch, mean actions, paired launch and initial pose across targets, '
                            'common initial motion pose across slots, fixed batch order; '
                            'batch RNG seeded by the last shot seed; stochastic recovery draws '
                            'depend on batch width (use the same concurrency when comparing checkpoints). '
                            'configured recovery, no timed relaunch. Early estimate/miss termination disabled; '
                            'physical and movement-boundary termination retained.',
                'definitions': {
                    'return_in_rate': 'Post-contact net clearance followed by a first bounce inside singles court '
                                      '(-4.11<x<4.11, 0<y<11.89), divided by all shots. Clearance uses the training geometry and active ball radius.',
                    'unresolved': 'Contact without an observed later landing before termination/step limit; not counted as in.',
                    'landing_error_m': 'XY distance of first observed post-contact landing to target, including out landings; missing excluded.',
                    'estimated_in': 'Lookup-table prediction at contact; reported separately from measured landing.',
                    'regularization': 'Squared residual action means and squared action-mean excess beyond +/-1, '
                                      'with configured weights. No PPO actor/critic training loss during validation.',
                    'overall': 'Random group only; quartile and tail groups are reported separately, never pooled for success rates.',
                    'selection': 'Presets label requested percentile heights; actual preview intercepts and selection distances are stored. '
                                 'This is a fixed training-pool benchmark, not a held-out dataset.'}}
    (output/'validation_config.json').write_text(json.dumps(metadata, indent=2, default=str)+'\n')
    return output, suite, rows, temporary


def _empty_shot(case):
    return {'case': case, 'steps': [], 'contact_step': None, 'landing_xyz_m': None,
            'return_in': False, 'unresolved': False, 'landing_error_m': None,
            'min_ball_racket_distance_m': None, 'total_reward': 0., 'end_reason': 'step_limit'}


def _reset_slots(player, ids, ball_indices):
    """Reset only selected slots, without relaunching any other flight."""
    import torch

    task = player.task
    task._reset_reaction_buf[:] = False
    recovery = task._reset_recovery_buf.clone()
    task._reset_recovery_buf[:] = False
    task._reset_reaction_buf[ids] = True
    generator = task._physics_player.task._ball_generator
    generator.sample_idx[ids.to(generator.sample_idx.device)] = torch.as_tensor(
        ball_indices, device=generator.sample_idx.device, dtype=generator.sample_idx.dtype)
    obs = player.env_reset(ids)
    recovery[ids] = False
    task._reset_recovery_buf[:] = recovery
    return obs


def rollout_batch(player, args, cases):
    """Advance all slots together; retain metrics only until each shot finishes.

    A short final batch uses the existing simulator allocation. Unused/finished
    slots receive zero high-level actions and are reset if they terminate, so
    invalid states cannot leak into subsequent batched network calls.
    """
    import torch
    from vid2player.utils.config import set_seed

    task = player.task
    physics = task._physics_player.task
    width = task.num_envs
    if not 0 < len(cases) <= width:
        raise ValueError('Validation batch must fit the allocated environments.')
    # The original single-env evaluator always used initial motion row zero.
    # Preserve that pose for every slot rather than confounding targets with
    # different initialization rows selected by the training data loader.
    mvae = task._mvae_player
    mvae._init_data[:width] = mvae._init_data[:1].clone().expand_as(mvae._init_data[:width])
    task._reset_reaction_buf[:] = False
    task._reset_recovery_buf[:] = False
    # GPU state setters are deferred until simulate() and must be called only
    # once per step. Per-slot env_reset calls discard all but the final slot's
    # pending actor/DOF reset on the GPU pipeline (CPU applies them immediately).
    # Fixed-evaluation motion resets are deterministic; random targets/timers
    # drawn during reset are replaced below. Seed subsequent stochastic recovery
    # from the last real case, including when padding a short final batch.
    set_seed(cases[-1]['seed'], False)
    batch_cases = [cases[min(i, len(cases)-1)] for i in range(width)]
    _reset_slots(player, torch.arange(width, device=task.device),
                 [case['ball_index'] for case in batch_cases])
    task._tar_time_total[:] = args.eval_steps+1
    targets = [case['target_xyz_m'] for case in batch_cases]
    task._target_bounce_pos[:] = torch.tensor(targets, device=task.device)
    task._compute_observations()
    obs = player.obs_to_torch(task.obs_buf.to(player.device))
    player.get_batch_size(obs['obs'], 1)
    if player.is_rnn:
        player.init_rnn()
    low_player = task._physics_player
    if getattr(low_player, 'is_rnn', False):
        low_player.batch_size = width
        low_player.init_rnn()
    shots = [_empty_shot(case) for case in cases]
    active = np.zeros(width, dtype=bool)
    active[:len(cases)] = True
    aux_weight = task.cfg_v2p.get('aux_loss_specs', {}).get('dof_res', 0.)
    bounds_weight = player.config.get('bounds_loss_coef', 0.) or 0.
    weights = task.cfg_v2p.get('reward_weights', {})
    # Use the physical outcome before any reward weighting or racket-face gates.
    tracker = getattr(task, '_return_curriculum', None)
    track_locally = tracker is None
    if track_locally:
        # Legacy policies do not run a return curriculum during env_step.
        from vid2player.utils.return_curriculum import ReturnCurriculum
        tracker = ReturnCurriculum(width, task.device, {}, {}, {}, dt=physics.dt,
                                   ball_radius=physics._ball_physics.radius)
    for step in range(args.eval_steps):
        with torch.no_grad():
            action = player.get_action(obs, is_determenistic=True).clone()
        means = _cpu(action)
        bad = ~np.isfinite(means).all(axis=1)
        for i in np.flatnonzero(active & bad):
            shots[i]['end_reason'] = 'nonfinite_action'
            active[i] = False
        if not active.any():
            break
        action[torch.as_tensor(~active, device=action.device)] = 0
        obs, reward, done, info = player.env_step(player.env, action)
        impact = getattr(physics, '_has_ground_impact_now', physics._has_bounce_now)
        impact_pos = getattr(physics, '_ground_impact_pos', physics._bounce_pos)
        if track_locally:
            tracker.step(task._ball_pos, task._ball_vel, physics._has_racket_ball_contact_now,
                         impact, impact_pos, task._target_bounce_pos, task._est_bounce_valid)
        in_court = _cpu(tracker.in_court)
        # Transfer each batched tensor once per step, not once per shot.
        ball, racket, root, bodies, contact, bounce_now, bounce, estimated = [
            _cpu(v) for v in (task._ball_pos, task._racket_pos, task._root_pos,
                             physics._rigid_body_pos, physics._has_racket_ball_contact,
                             impact, impact_pos, task._est_bounce_in)]
        rewards = _cpu(reward).reshape(width, -1)[:, 0]
        dones = _cpu(done).reshape(-1).astype(bool)
        finite = (np.isfinite(ball).all(axis=1) & np.isfinite(racket).all(axis=1)
                  & np.isfinite(root).all(axis=1) & np.isfinite(bodies).all(axis=(1, 2))
                  & np.isfinite(rewards))
        raw = None if info.get('sub_rewards') is None else _cpu(info['sub_rewards'])
        names = [] if raw is None else info['sub_rewards_names'].split(',')
        for i in np.flatnonzero(active):
            shot = shots[i]
            mean = means[i]
            residual = mean[task._num_mvae_action:task._num_mvae_action+task._num_res_dof_action]
            aux = float(np.square(residual).sum())
            bounds = float(np.square(np.maximum(np.abs(mean)-1, 0)).sum())
            value = _number(rewards[i])
            if value is not None:
                shot['total_reward'] += value
            distance = _number(np.linalg.norm(ball[i]-racket[i]))
            closest = shot['min_ball_racket_distance_m']
            if distance is not None:
                shot['min_ball_racket_distance_m'] = distance if closest is None else min(closest, distance)
            # Never count an incoming or ambiguous same-control-step bounce.
            if shot['landing_xyz_m'] is None and shot['contact_step'] is not None and bounce_now[i]:
                if np.isfinite(bounce[i]).all():
                    shot['landing_xyz_m'] = bounce[i].tolist()
                    shot['return_in'] = bool(in_court[i])
            if shot['contact_step'] is None and contact[i]:
                shot['contact_step'] = step+1
            components = {} if raw is None else dict(zip(names, [_number(v) for v in raw[i]]))
            weighted = {k: None if v is None else _number(v*weights.get(k[:-7], 0.)) for k, v in components.items()}
            ended = dones[i] or not finite[i]
            if ended:
                outside = np.any(root[i, :2] < task.cfg_v2p['court_min']) or np.any(root[i, :2] > task.cfg_v2p['court_max'])
                shot['end_reason'] = 'nonfinite_state' if not finite[i] else ('movement_boundary' if outside else 'episode_termination')
            shot['steps'].append({'step': step+1, 'time_s': (step+1)*physics.dt, 'reward': value,
                                 'cumulative_reward': shot['total_reward'], 'ball_racket_distance_m': distance,
                                 'contact': shot['contact_step'] is not None, 'estimated_in': bool(estimated[i]),
                                 'reward_components': components, 'weighted_reward_components': weighted,
                                 'aux_dof_res_loss': _number(aux), 'bounds_loss': _number(bounds),
                                 'weighted_aux_dof_res_loss': _number(aux*aux_weight),
                                 'weighted_bounds_loss': _number(bounds*bounds_weight),
                                 'ball_xyz_m': [_number(v) for v in ball[i]]})
            if ended or shot['landing_xyz_m'] is not None:
                if not ended:
                    shot['end_reason'] = 'landing_observed'
                active[i] = False
        if not active.any() or step+1 == args.eval_steps:
            break
        # Park unsafe/completed slots before the next forward pass. Healthy
        # completed slots may keep simulating but never contribute more metrics.
        parked = np.flatnonzero(~active & (dones | ~finite | bad))
        if len(parked):
            _reset_slots(player, torch.as_tensor(parked, device=task.device), [0]*len(parked))
            for states in (getattr(player, 'states', None), getattr(low_player, 'states', None)):
                if states is not None:
                    for state in states:
                        state[:, torch.as_tensor(parked, device=state.device)] = 0
        task._reset_reaction_buf[:] = False
        task._reset_recovery_buf[torch.as_tensor(~active, device=task.device)] = False
        obs = player.env_reset(torch.empty(0, dtype=torch.long, device=task.device))
    for shot in shots:
        landing = shot['landing_xyz_m']
        shot['unresolved'] = shot['contact_step'] is not None and landing is None
        if landing is not None:
            shot['landing_error_m'] = float(np.linalg.norm(np.array(landing[:2])-shot['case']['target_xyz_m'][:2]))
    return shots


def rollout_shot(player, args, case):
    """Single-environment compatibility wrapper around the batched protocol."""
    return rollout_batch(player, args, [case])[0]


def aggregate(shots):
    def mean(key):
        values = [shot[key] for shot in shots if shot[key] is not None]
        return float(np.mean(values)) if values else None
    n = len(shots)
    components = sorted({k for s in shots for r in s['steps'] for k in r['weighted_reward_components']})
    return {'shots': n, 'contacts': sum(s['contact_step'] is not None for s in shots),
            'contact_rate': sum(s['contact_step'] is not None for s in shots)/n if n else None,
            'return_in_rate': sum(s['return_in'] for s in shots)/n if n else None,
            'observed_landings': sum(s['landing_xyz_m'] is not None for s in shots),
            'unresolved': sum(s['unresolved'] for s in shots),
            'estimated_in_rate': sum(bool(s['steps']) and s['steps'][-1]['estimated_in'] and s['contact_step'] is not None
                                     for s in shots)/n if n else None,
            'mean_landing_error_m': mean('landing_error_m'),
            'mean_min_ball_racket_distance_m': mean('min_ball_racket_distance_m'),
            'mean_total_reward': mean('total_reward'),
            'mean_weighted_reward_component_totals': {
                k: float(np.mean([sum(r['weighted_reward_components'].get(k) or 0 for r in s['steps']) for s in shots]))
                for k in components},
            'mean_regularization_totals': {
                k: float(np.mean([sum(r[k] or 0 for r in s['steps']) for s in shots])) if n else None
                for k in ('weighted_aux_dof_res_loss', 'weighted_bounds_loss')},
            'termination_reasons': dict(Counter(s['end_reason'] for s in shots))}


def save_validation_plot(filename, shots, summary):
    from matplotlib import cm
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    figure = Figure(figsize=(16, 13), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 3).ravel()
    presets, targets = list(BALL_PRESETS), list(RETURN_TARGETS)
    cmap = cm.get_cmap('viridis').copy()
    cmap.set_bad('#555555')
    for ax, field, title in zip(axes[:3], ['contact_rate', 'return_in_rate', 'mean_landing_error_m'],
                               ['Quartile contact rate', 'Quartile measured return-in rate', 'Quartile landing error (m; observed only)']):
        grid = np.array([[summary['by_preset_target'][p][t][field] for t in targets] for p in presets], dtype=float)
        im = ax.imshow(np.ma.masked_invalid(grid), aspect='auto', vmin=0,
                       vmax=1 if field.endswith('rate') else None, cmap=cmap)
        ax.set(xticks=range(3), xticklabels=targets, yticks=range(len(presets)), yticklabels=presets, title=title)
        for i in range(len(presets)):
            for j in range(3):
                stats = summary['by_preset_target'][presets[i]][targets[j]]
                n = stats['observed_landings'] if field == 'mean_landing_error_m' else stats['shots']
                label = 'n/a' if not np.isfinite(grid[i, j]) else f'{grid[i,j]:.2f}'
                color = 'white'
                if np.isfinite(grid[i, j]):
                    rgb = im.cmap(im.norm(grid[i, j]))[:3]
                    color = 'black' if np.dot(rgb, [.299, .587, .114]) > .55 else 'white'
                ax.text(j, i, f'{label} (n={n})', ha='center', va='center', color=color, fontsize=8)
        figure.colorbar(im, ax=ax, shrink=.8)
    x = np.arange(1, len(shots)+1)
    for ax, field, title in zip(axes[3:6], ['total_reward', 'min_ball_racket_distance_m', 'landing_error_m'],
                               ['Episode reward', 'Closest ball–racket distance (m)', 'Landing-to-target error (m)']):
        ax.plot(x, [np.nan if s[field] is None else s[field] for s in shots], '.-')
        if all(s[field] is None for s in shots):
            ax.text(.5, .5, 'No observed values', transform=ax.transAxes, ha='center')
        ax.set(title=title, xlabel='Shot index')
        ax.grid(alpha=.25)
    names = sorted({k for s in shots for r in s['steps'] for k in r['weighted_reward_components']})
    for name in names:
        axes[6].plot(x, [sum(r['weighted_reward_components'].get(name) or 0 for r in s['steps']) for s in shots], label=name)
    axes[6].set(title='Weighted reward component totals', xlabel='Shot index')
    if names:
        axes[6].legend(fontsize=8)
    for key in ['weighted_aux_dof_res_loss', 'weighted_bounds_loss']:
        axes[7].plot(x, [sum(r[key] or 0 for r in s['steps']) for s in shots], label=key)
    axes[7].set(title='Regularization totals (no PPO update)', xlabel='Shot index')
    axes[7].legend(fontsize=8)
    groups = summary['by_group']
    reasons = sorted({reason for stats in groups.values() for reason in stats['termination_reasons']})
    positions = np.arange(len(reasons))
    for i, (group, stats) in enumerate(groups.items()):
        axes[8].barh(positions+(i-1)*.24,
                     [stats['termination_reasons'].get(reason, 0) for reason in reasons],
                     height=.24, label=group)
    axes[8].set(yticks=positions, yticklabels=reasons, title='Termination reasons by group', xlabel='Shots')
    axes[8].legend(fontsize=8)
    # Preserve one compact nine-panel artifact; group boundaries make per-shot
    # traces interpretable without pooling deliberately different distributions.
    begin = 0
    for group, color in [('random', '#dceafa'), ('quartile', '#e4f0df'), ('tail', '#fae7db')]:
        size = groups[group]['shots']
        if size:
            for ax in axes[3:8]:
                ax.axvspan(begin+.5, begin+size+.5, color=color, alpha=.35, zorder=0)
                ax.axvline(begin+.5, color='gray', lw=.6)
                ax.text(begin+(size+1)/2, .98, group, transform=ax.get_xaxis_transform(),
                        ha='center', va='top', fontsize=8,
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .7, 'pad': 1})
            begin += size
    def rate(value):
        return 'n/a' if value is None else f'{value:.1%}'
    overall = summary['overall']
    error = overall['mean_landing_error_m']
    error_label = 'n/a' if error is None else f'{error:.2f} m'
    group_labels = ' | '.join(
        f"{group}: n={stats['shots']}, contact {rate(stats['contact_rate'])}, in {rate(stats['return_in_rate'])}"
        for group, stats in groups.items() if group != 'random')
    figure.suptitle(
        f"Random sample (n={overall['shots']}): contact {rate(overall['contact_rate'])} | "
        f"measured in {rate(overall['return_in_rate'])} | unresolved {overall['unresolved']} | "
        f"landing error {error_label} (n={overall['observed_landings']})\n"
        f"{group_labels}\nQuartile heatmaps only; errors exclude missing landings; returns require net clearance", fontsize=11)
    figure.savefig(filename, dpi=150)


def validate_controller(player, args, evaluation):
    import torch

    output, suite, rows, temporary = evaluation
    try:
        checkpoint = torch.load(args.eval_checkpoint, map_location=player.device)
        player.model.load_state_dict(checkpoint['model'], strict=True)
        if player.normalize_input:
            player.running_mean_std.load_state_dict(checkpoint['running_mean_std'])
        player.model.eval()
        shots = []
        width = player.task.num_envs
        for begin in range(0, len(suite), width):
            shots.extend(rollout_batch(player, args, suite[begin:begin+width]))
            print(f'Validation {len(shots)}/{len(suite)} shots ({width} concurrent environments)', flush=True)
        grouped = {group: [s for s in shots if s['case']['group'] == group]
                   for group in ('random', 'quartile', 'tail')}
        diagnostic_presets = {**BALL_PRESETS, **TAIL_PRESETS}
        summary = {'overall_group': 'random', 'overall': aggregate(grouped['random']),
                   'total_attempts': len(shots),
                   'by_group': {group: aggregate(items) for group, items in grouped.items()},
                   'by_preset': {p: aggregate([s for s in shots if s['case']['preset'] == p])
                                 for p in diagnostic_presets},
                   'by_target': {t: aggregate([s for s in grouped['random'] if s['case']['target'] == t])
                                 for t in RETURN_TARGETS},
                   'by_preset_target': {p: {t: aggregate([s for s in shots if s['case']['preset'] == p and s['case']['target'] == t])
                                            for t in RETURN_TARGETS} for p in diagnostic_presets}}
        (output/'values.json').write_text(json.dumps({'summary': summary, 'shots': shots, 'launch_rows': rows.tolist()},
                                                    separators=(',', ':'), allow_nan=False)+'\n')
        save_validation_plot(output/'metrics.png', shots, summary)
        print('Saved validation:', output.resolve())
        for group, stats in summary['by_group'].items():
            print('{}: {} shots; contact {}; measured in {}; observed landings {}; unresolved {}'.format(
                group, stats['shots'], 'n/a' if stats['contact_rate'] is None else f"{stats['contact_rate']:.1%}",
                'n/a' if stats['return_in_rate'] is None else f"{stats['return_in_rate']:.1%}",
                stats['observed_landings'], stats['unresolved']))

    finally:
        temporary.cleanup()
