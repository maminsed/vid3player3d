"""Small, repeatable physics evaluations with CPU-rendered court videos.

Video rendering uses PIL and ffmpeg. Pass --headless to run without a viewer
or display server; otherwise evaluation also opens the native physics viewer.
Simulation and policy inference still use the configured IsaacGym device.
"""
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from vid2player.utils.tennis_court import NET_HEIGHT_M
from vid2player.utils.racket_diagnostics import racket_ball_snapshot, racket_geometry


BALL_PRESETS = {
    f'{side}_{level}': (x, quantile)
    for side, x in [('left', -2.), ('center', 0.), ('right', 2.)]
    for level, quantile in [('low', .25), ('mid', .5), ('high', .75)]
}
TAIL_PRESETS = {
    f'{side}_{level}': (x, quantile)
    for side, x in [('left', -2.), ('center', 0.), ('right', 2.)]
    for level, quantile in [('tail_low', .05), ('tail_high', .95)]
}
RETURN_TARGETS = {'left': (-3.,10.,0.), 'center': (0.,10.,0.), 'right': (3.,10.,0.)}


def resolve_evaluation_rewards(checkpoint, cfg, cfg_train):
    """Freeze return schedules at checkpoint age, in training transitions."""
    from vid2player.utils.reward_schedule import LinearRewardSchedule, PiecewiseRewardSchedule

    task = cfg['env']['vid2player']
    if task.get('reward_type') != 'return_curriculum':
        return None
    training = cfg_train['params']['config']
    stem = Path(checkpoint).stem
    match = re.search(r'(?:^|_)epoch_?(\d+)(?=_|$)', stem, re.IGNORECASE)
    if match:
        epoch, source = int(match.group(1)), 'checkpoint_filename'
    elif re.search(r'(?:^|_)latest$', stem, re.IGNORECASE):
        epoch, source = int(training['max_epochs']), 'max_epochs'
    else:
        return {'source': 'configured_fixed_rewards', 'epoch': None, 'frame': None}
    num_envs = cfg['env'].get('training_num_envs', cfg['env']['numEnvs'])
    horizon = training['horizon_length']
    frame = epoch * num_envs * horizon
    curriculum = task.get('return_curriculum', {})
    for group in ('weights', 'scales'):
        destination = task.setdefault('reward_' + group, {})
        for name, spec in curriculum.get(group + '_schedule', {}).items():
            if spec.get('enabled', True):
                schedule_type = PiecewiseRewardSchedule if 'segments' in spec else LinearRewardSchedule
                destination[name] = schedule_type(
                    spec, allow_zero=(group == 'weights' or name == 'phase')).value(frame)
    return {'source': source, 'epoch': epoch, 'frame': frame,
            'training_num_envs': num_envs, 'horizon_length': horizon,
            'reward_weights': task.get('reward_weights', {}).copy(),
            'reward_scales': task.get('reward_scales', {}).copy()}


def configure_eval_args(args):
    if not args.eval_checkpoint or not Path(args.eval_checkpoint).is_file():
        raise ValueError('--eval_checkpoint must name an existing .pth file; evaluation never falls back to another policy.')
    if args.eval_steps < 1:
        raise ValueError('--eval_steps must be positive.')
    if args.eval_ball not in BALL_PRESETS:
        raise ValueError('--eval_ball must be one of: ' + ', '.join(BALL_PRESETS))
    if args.eval_target not in RETURN_TARGETS:
        raise ValueError('--eval_target must be left, center or right.')
    for value in (args.eval_ball_x, args.eval_ball_height):
        if value is not None and not np.isfinite(value):
            raise ValueError('Incoming ball coordinates must be finite.')
    if args.eval_ball_height is not None and args.eval_ball_height <= 0:
        raise ValueError('--eval_ball_height must be positive.')
    from vid2player.utils.shot_closeup import validate_render_device
    validate_render_device(args.rl_device)
    args.test, args.play, args.train = True, True, False
    args.resume = False
    if args.headless:
        args.graphics_device_id = -1
    args.num_envs = 1
    args.record = args.record_scenepic = False
    if args.seed is None:
        args.seed = 123


def load_ball_intercepts(filename):
    """Read the full training distribution in bounded chunks, without simulation.

    Match the historical preview point nearest Y=-13, rather than mixing launch
    heights, apices, or interpolated crossings into the preset definition.
    """
    data = np.load(filename, mmap_mode='r')
    if data.ndim != 2 or data.shape[1] != 307 or not len(data):
        raise ValueError('Expected incoming ball data with shape [N,307].')
    intercepts = np.empty((len(data), 3), dtype=np.float32)
    valid = np.empty(len(data), dtype=bool)
    for start in range(0, len(data), 8192):
        rows = data[start:start+8192]
        trajectories = rows[:, 7:].reshape(-1, 100, 3)
        nearest = np.abs(trajectories[:, :, 1]+13).argmin(axis=1)
        points = trajectories[np.arange(len(rows)), nearest]
        intercepts[start:start+len(rows)] = points
        valid[start:start+len(rows)] = np.isfinite(rows).all(axis=1) & (np.abs(points[:, 1]+13) < .75)
    if not valid.any():
        raise ValueError('No finite incoming trajectory reaching the near baseline was found.')
    return data, intercepts, valid


def select_ball_case(filename, preset='center_mid', x=None, height=None):
    """Select a repeatable real trajectory near a training-height quantile."""
    desired_x, quantile = BALL_PRESETS[preset]
    desired_x = desired_x if x is None else x
    data, full_intercepts, full_valid = load_ball_intercepts(filename)
    desired_z = float(np.quantile(full_intercepts[full_valid, 2], quantile)) if height is None else height
    indices = np.linspace(0, len(data)-1, min(len(data),8192), dtype=int)
    sampled = np.asarray(data[indices])
    intercepts, valid = full_intercepts[indices], full_valid[indices]
    score = (intercepts[:,0]-desired_x)**2 + 4*(intercepts[:,2]-desired_z)**2
    score[~valid] = np.inf
    selected = int(score.argmin())
    if not np.isfinite(score[selected]):
        raise ValueError('No finite incoming trajectory reaching the near baseline was found.')
    case = {'preset':preset, 'source_row':int(indices[selected]),
            'requested_height_quantile': quantile if height is None else None,
            'source_file':str(filename), 'requested_intercept_xz_m':[desired_x,desired_z],
            'preview_intercept_xyz_m':intercepts[selected].tolist(),
            'launch_xyz_m':sampled[selected,:3].tolist(),
            'launch_velocity_mps':sampled[selected,3:6].tolist(),
            'launch_spin_hz':float(sampled[selected,6])}
    return sampled[selected:selected+1].copy(), case


def prepare_evaluation(args, cfg, cfg_train):
    if cfg['name'] not in ('MVAEControllerVis','PhysicsMVAEController') or cfg['env']['vid2player'].get('dual_mode'):
        raise ValueError('Evaluation supports single-player PhysicsMVAEController configs.')
    reward_progress = resolve_evaluation_rewards(args.eval_checkpoint, cfg, cfg_train)
    rows,case = select_ball_case(cfg['env']['vid2player']['ball_traj_file'],args.eval_ball,
                                args.eval_ball_x,args.eval_ball_height)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = Path(args.eval_output or ('out/controller_eval/'+getattr(args, 'cfg_name', args.cfg)+'_'+
                                     Path(args.eval_checkpoint).stem+'_'+stamp))
    output.mkdir(parents=True,exist_ok=False)
    temporary = tempfile.TemporaryDirectory(prefix='controller_launch_')
    ball_file = Path(temporary.name)/'launch.npy'
    np.save(ball_file,rows)
    cfg['name'] = 'PhysicsMVAEController'
    cfg['env']['is_train'] = False
    task = cfg['env']['vid2player']
    task['test_mode'] = 'fixed_evaluation'
    task['ball_traj_file_test'] = str(ball_file)
    cfg_train['params']['config']['pretrained_model_cp'] = None
    cfg_train['params']['load_checkpoint'] = False
    cfg_train['params']['config']['load_checkpoint'] = False
    metadata = {'checkpoint':str(Path(args.eval_checkpoint).resolve()),'seed':args.seed,
                'steps':args.eval_steps,'ball':case,'return_target_xyz_m':RETURN_TARGETS[args.eval_target],
                'camera':{'eye':[0,-28,9],'target':[0,-1,0],'vertical_fov_degrees':45,'size':[768,720]},
                'protocol':'One fixed single-ball flight, centered root reset, mean policy actions, configured recovery behavior, no timed relaunch.',
                'launch_data':'rollout.npz:launch_row (temporary simulator input is removed after evaluation)',
                'reward_schedule':reward_progress,
                'config':cfg,'training_config':cfg_train}
    (output/'evaluation_config.json').write_text(json.dumps(metadata,indent=2,default=str)+'\n')
    return output,case,temporary


def _font(size=18):
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


class CourtRenderer:
    """Fixed perspective court with simulated skeleton, racket and ball."""
    def __init__(self, body_names, court_min, court_max):
        names = {name: i for i, name in enumerate(body_names)}
        chains = [['Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe'],
                  ['Pelvis', 'R_Hip', 'R_Knee', 'R_Ankle', 'R_Toe'],
                  ['Pelvis', 'Torso', 'Spine', 'Chest', 'Neck', 'Head'],
                  ['Chest', 'L_Thorax', 'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand'],
                  ['Chest', 'R_Thorax', 'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand']]
        self.edges = [(names[a], names[b]) for chain in chains for a, b in zip(chain, chain[1:])
                      if a in names and b in names]
        self.font = _font()
        # Same eye, target, 45-degree vertical FOV and image size as the
        # MVAE reconstruction CourtCamera. Centered behind the near baseline.
        self.camera = np.array([10., -28., 9.])
        forward = np.array([0., -1., 0.]) - self.camera
        self.forward = forward / np.linalg.norm(forward)
        right = np.cross(self.forward, [0., 0., 1.])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)
        self.focal = .5*720/np.tan(np.deg2rad(45.)/2)
        self.background = Image.new('RGB', (768, 720), (27, 62, 47))
        draw = ImageDraw.Draw(self.background)
        draw.polygon(self.project([[-5.485,-11.89,0], [5.485,-11.89,0],
                                   [5.485,11.89,0], [-5.485,11.89,0]]), fill=(35,85,132))
        for x in [-5.485, -4.115, 4.115, 5.485]:
            self.line(draw, [[x,-11.89,0], [x,11.89,0]], 'white')
        for y in [-11.89, 11.89]:
            self.line(draw, [[-5.485,y,0], [5.485,y,0]], 'white')
        for y in [-6.4,6.4]:
            self.line(draw, [[-4.115,y,0], [4.115,y,0]], 'white')
        self.line(draw, [[0,-6.4,0], [0,6.4,0]], 'white')
        for z in [.2,.4,.6,.8,NET_HEIGHT_M]:
            self.line(draw, [[-6.395,0,z], [6.395,0,z]], (195,195,195))
        for x in [-6.395,6.395]:
            self.line(draw, [[x,0,0], [x,0,NET_HEIGHT_M]], 'white', 3)
        a,b = court_min,court_max
        self.line(draw, [[a[0],a[1],.01], [b[0],a[1],.01], [b[0],b[1],.01],
                         [a[0],b[1],.01], [a[0],a[1],.01]], (230,140,75))

    def project(self, points):
        delta = np.asarray(points) - self.camera
        depth = np.maximum(delta @ self.forward, .1)
        pixels = np.column_stack((384 + self.focal * (delta @ self.right) / depth,
                                  360 - self.focal * (delta @ self.up) / depth))
        return [tuple(p) for p in pixels]

    def line(self, draw, points, color, width=2):
        if np.isfinite(points).all():
            draw.line(self.project(points), fill=color, width=width)

    def render(self, bodies, ball, racket, normal, target, trail, lines):
        frame = self.background.copy()
        draw = ImageDraw.Draw(frame)
        ring = None
        for a,b in self.edges:
            self.line(draw, bodies[[a,b]], (105,200,255), 4)
        if np.isfinite(racket).all() and np.isfinite(normal).all():
            normal = normal / max(np.linalg.norm(normal), 1e-8)
            axis = np.cross(normal, [0.,0.,1.])
            if np.linalg.norm(axis) < .01:
                axis = np.cross(normal, [0.,1.,0.])
            axis /= max(np.linalg.norm(axis), 1e-8)
            other = np.cross(normal, axis)
            theta = np.linspace(0, 2*np.pi, 24)
            ring = racket + .15*(np.cos(theta)[:,None]*axis + np.sin(theta)[:,None]*other)
            self.line(draw, ring, (255,185,90), 3)
        if len(trail) > 1:
            self.line(draw, trail, (220,220,105))
        for pos,color,radius in [(target,(255,170,70),6), (ball,(245,255,60),5)]:
            if np.isfinite(pos).all():
                x,y = self.project([pos])[0]
                draw.ellipse((x-radius,y-radius,x+radius,y+radius), fill=color)
        draw.rectangle((12,12,650,22+len(lines)*24), fill=(12,20,28))
        for i,line in enumerate(lines):
            draw.text((22,20+i*24), line, font=self.font, fill='white')
        draw.text((18,690), 'Blue: body | yellow: ball | orange: racket / target / boundary', font=self.font, fill='white')
        return frame


def _cpu(value):
    return value.detach().cpu().numpy().copy()


def _number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def phase_metrics(task):
    """Mirror the configured reward's phase term (ordinary, unwrapped error).

    This is a multiplier of the proximity reward, not an additive reward.
    Recovery/contact masks are reported separately from this factor.
    """
    reward_type = task.cfg_v2p.get('reward_type', 'return')
    swing = task._mvae_player._swing_type
    if reward_type == 'return_w_estimate':
        swing = task._mvae_player._swing_type_cycle
    swing = int(swing[0].item())
    target = (3. if swing == -1 else np.pi) if reward_type in ('reach', 'return_curriculum') else (3. if swing >= 2 else np.pi)
    phase = _number(task._phase_pred[0].item())
    error = None if phase is None else phase - target
    scale = task._reward_scales.get('phase', 10.)
    factor = None if error is None else float(np.exp(-scale * error**2))
    return {'phase_rad': phase, 'phase_target_rad': target, 'phase_error_rad': error,
            'phase_reward_factor': factor, 'phase_scale': scale, 'swing_type': swing,
            'is_reaction': bool(task._tar_action[0].item() == 1),
            'phase_enabled': bool(task.cfg_v2p.get('predict_phase', True))}


def interception_metrics(task):
    window = getattr(task, '_interception_window', None)
    if window is None:
        return {}
    mode = task.cfg_v2p.get('racket_phase_correction', {}).get('mode', 'legacy')
    phase = float(task._phase_pred[0].item())
    swing = int(task._mvae_player._swing_type[0].item())
    gate = float(window.weight[0].item()) if mode == 'interception_window' and 2. < phase < 3.2 and swing in (1, 2) else 0.
    from vid2player.utils.konia_transform import rotation_matrix_to_angle_axis
    delta = getattr(task._mvae_player, '_racket_delta', None)
    angles = [0., 0.] if delta is None else _cpu(rotation_matrix_to_angle_axis(delta[:1]).norm(dim=-1))[0] * 180 / np.pi
    return {'interception_valid': bool(window.valid[0].item()),
            'interception_eta_at_action_s': _number(window.eta[0].item()) if window.valid[0] else None,
            'interception_time_from_launch_s': _number(window.deadline[0].item()) if window.valid[0] else None,
            'interception_x_m': _number(window.position[0, 0].item()) if window.valid[0] else None,
            'interception_y_m': _number(window.position[0, 1].item()) if window.valid[0] else None,
            'interception_z_m': _number(window.position[0, 2].item()) if window.valid[0] else None,
            'interception_swing_type': int(window.side[0].item()) if window.valid[0] else -1,
            'interception_window_active': bool(window.active[0].item()),
            'interception_blend_weight': _number(window.weight[0].item()),
            'racket_preset_gate': gate,
            'racket_elbow_preset_rotation_deg': _number(angles[0]),
            'racket_wrist_preset_rotation_deg': _number(angles[1]),
            'interception_preview_error_m': _number(window.preview_error[0].item())}


def orientation_metrics(task):
    """Separate the new reward's opportunity window from the old preset predictor."""
    helper = getattr(task, '_racket_orientation', None)
    if helper is None or helper.settings.gate_mode != 'player_reach':
        return {}
    chosen = bool(helper.opportunity_valid[0].item())
    active = (helper.valid & ~helper.contact_seen & (helper.last_time_gate > 0)
              & (helper.last_reach_gate > 0))
    return {'orientation_prediction_valid': bool(helper.valid[0].item()),
            'orientation_window_locked': bool(helper.locked[0].item()),
            'orientation_intended_stroke': int(helper.stroke[0].item()),
            'orientation_intended_face_sign': _number(helper.face_sign[0].item()),
            'orientation_contact_alignment': _number(helper.contact_alignment[0].item()) if helper.contact_seen[0] and helper.face_sign[0] != 0 else None,
            'orientation_interval_start_s': _number(helper.start[0].item()) if chosen else None,
            'orientation_interval_end_s': _number(helper.end[0].item()) if chosen else None,
            'orientation_time_gate': _number(helper.last_time_gate[0].item()),
            'orientation_reachability_gate': _number(helper.last_reach_gate[0].item()),
            'orientation_preparation_active': bool(active[0].item()),
            'orientation_preparation_total': _number(helper.preparation_total[0].item()),
            'orientation_preparation_budget_spent': _number(helper.preparation_paid[0].item()),
            'orientation_impact_total': _number(helper.impact_total[0].item()),
            'orientation_impact_error_deg': _number(helper.impact_angle[0].item()) if helper.contact_seen[0] else None}


def save_metrics_plot(filename, metrics, fps):
    """Plot rewards and phase, with reward components zoomed around first contact."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    times = np.asarray([row['time_s'] for row in metrics])
    component_names = list(dict.fromkeys(
        name for row in metrics for name in row.get('weighted_reward_components', {})))
    panels = [('Step reward', 'Reward', [('reward',[row['reward'] for row in metrics])]),
              ('Predicted and target phase', 'Phase (radians)',
               [('predicted',[row['phase_rad'] for row in metrics]),
                ('target',[row['phase_target_rad'] for row in metrics])]),
              ('Reward components over time (weighted)', 'Reward contribution / step',
               [(name, [row.get('weighted_reward_components', {}).get(name, np.nan)
                        for row in metrics]) for name in component_names])]
    contact = next((row['time_s'] for row in metrics if row['has_contact']),None)
    panels.append(('Reward components at first contact (±0.5 s)', 'Reward contribution / step',
                   panels[2][2] if contact is not None else []))
    figure = Figure(figsize=(12,8), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2,2).ravel()
    for axis,(title,label,curves) in zip(axes,panels):
        for name,values in curves:
            values = np.asarray([np.nan if value is None else value for value in values])
            axis.plot(times,values,label=name,linewidth=1.8)
        if contact is not None:
            axis.axvline(contact,color='crimson',linewidth=2.2,linestyle='--',
                         label=f'first racket contact: {contact:.2f}s',zorder=5)
        axis.set(title=title,xlabel='Time (s)',ylabel=label)
        axis.set_xlim(0,max(float(times[-1]) if len(times) else 0.,1/fps))
        axis.grid(True,alpha=.25)
        if curves or contact is not None:
            axis.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=3, fontsize=7)
    if contact is not None:
        axes[3].set_xlim(contact - .25, contact + .25)
    else:
        axes[3].text(.5, .5, 'No racket contact detected',
                     ha='center', va='center', transform=axes[3].transAxes)
    contact_text = 'No racket contact detected' if contact is None else f'First racket contact: {contact:.2f}s'
    total_reward = metrics[-1]['cumulative_reward'] if metrics else 0.
    figure.suptitle(f"Evaluation | total reward {total_reward:.3f} | {contact_text}\n"
                   'Reward components include active weights; their sum is the step reward',fontsize=12)
    figure.savefig(filename,dpi=150)


def contact_interval_events(samples, step, control_dt, physics_dt, first_id):
    """Report every evidence-bearing interval, including latched/ground rejects.

    Adjacent evidence intervals are not necessarily distinct physical impacts.
    Timing brackets gym.simulate calls, not internal PhysX contact timestamps.
    """
    events = []
    for interval, sample in enumerate(samples):
        registered = bool(sample.get('accepted_contact', False))
        sensor = bool(sample.get('sensor_evidence', False))
        impulse = bool(sample.get('impulse_evidence', False))
        candidate = bool(sample.get('proximity_pass', False)) and (sensor or impulse)
        if not registered and not candidate:
            continue
        ground = bool(sample.get('ground_impact', False))
        latched = bool(sample.get('contact_already_latched', False))
        status = ('registered' if registered else 'rejected_ground_impact' if ground
                  else 'ignored_already_latched' if latched
                  else 'rejected_velocity_change' if sensor and not impulse else 'not_registered')
        events.append({'id': first_id + len(events), 'control_step': step,
                       'physics_interval': interval,
                       'time_start_s': (step-1)*control_dt + interval*physics_dt,
                       'time_end_s': (step-1)*control_dt + (interval+1)*physics_dt,
                       'registered': registered, 'status': status,
                       'sensor_evidence': sensor, 'impulse_evidence': impulse})
    return events


def evaluate_controller(player, args, evaluation):
    import torch
    import imageio.v2 as imageio
    from vid2player.utils.config import set_seed

    output,case,temporary = evaluation
    checkpoint = torch.load(args.eval_checkpoint,map_location=player.device)
    player.model.load_state_dict(checkpoint['model'],strict=True)
    if player.normalize_input:
        player.running_mean_std.load_state_dict(checkpoint['running_mean_std'])
    player.model.eval()
    task = player.task
    physics = task._physics_player.task
    from vid2player.utils.shot_closeup import ShotCloseupRenderer
    closeup = ShotCloseupRenderer(
        physics.humanoid_files[0],
        physics.gym.get_asset_rigid_body_names(physics.humanoid_asset),
        player.device, float(physics._ball_physics.radius))
    if getattr(physics, 'viewer', None) is not None:
        from isaacgym import gymapi
        physics.gym.viewer_camera_look_at(
            physics.viewer, None, gymapi.Vec3(10., -23., 6.), gymapi.Vec3(0., -11., 1.))
    # Read actual simulator properties, including density-derived legacy COM.
    racket_id = int(physics._contact_racket_ids.reshape(-1)[0].item())
    racket_prop = physics.gym.get_actor_rigid_body_properties(
        physics.envs[0], physics.humanoid_handles[0])[racket_id]
    com_local = [racket_prop.com.x, racket_prop.com.y, racket_prop.com.z]
    grip = task.cfg_v2p.get('grip', 'eastern')
    normal_local = [0., 1., 0.] if grip == 'eastern' else [0., 2**-.5, 2**-.5]
    diagnostics_metadata = {
        'schema_version': 3,
        'coordinates': 'Simulator world frame, meters; +Y toward opponent, +Z up.',
        'state_layout': 'XYZ position, XYZW quaternion, XYZ linear velocity m/s, XYZ angular velocity rad/s.',
        'frame_sampling': 'Post-control-step simulator state; original rollout arrays are preserved.',
        'physics_sampling': 'Pre/post gym.simulate intervals, NOT individual internal PhysX substeps. physics_control_step is 1-based; physics_interval_in_control_step is 0-based.',
        'physics_dt_s': float(physics.sim_params.dt),
        'physx_substeps': int(physics.sim_params.substeps),
        'racket_body_id': racket_id,
        'racket_com_local_m': com_local,
        'racket_mass_kg': float(racket_prop.mass),
        'racket_inertia_local_kg_m2': [[float(getattr(getattr(racket_prop.inertia, a), b))
                                       for b in 'xyz'] for a in 'xyz'],
        'racket_face_normal_local': normal_local,
        'face_normal_definition': 'Configured grip normal rotated by actual racket body quaternion; sign is a convention, not a chosen contacting side.',
        'surface_velocity_definition': 'v_COM + omega cross (ball_center - COM); proxy at ball center, NOT measured contact location.',
        'contact_force_definition': 'Net body contact force tensors in N, not pair-resolved impulses; short impacts may be absent.',
        'contact_evidence_definition': 'Contact requires swept proximity and vector delta-v beyond expected flight above tennis_contacts.min_velocity_change_mps. Sensors are diagnostic only. accepted_contact also excludes ground impact and previously latched contact.',
        'detector_evidence_available': bool(physics._tennis_contacts.enabled),
        'missing_contact_information': 'Exact contact point, contact normal and colliding shape pair are not provided by this recorder.',
        'ball_radius_m': float(physics._ball_physics.radius),
        'racket_dynamics': dict(vars(physics._racket_dynamics)),
        'tennis_contacts': dict(vars(physics._tennis_contacts)),
    }
    names = physics.gym.get_asset_rigid_body_names(physics.humanoid_asset)
    diagnostics_metadata['body_names'] = list(names)
    renderer = CourtRenderer(names,task.cfg_v2p['court_min'],task.cfg_v2p['court_max'])
    fps = 1./physics.dt
    set_seed(args.seed,False)
    physics._ball_generator.sample_idx[:] = 0
    task._reset_reaction_buf[:] = True
    task._reset_recovery_buf[:] = False
    obs = player.env_reset(torch.arange(1,device=task.device))
    player.get_batch_size(obs['obs'],1)
    if player.is_rnn:
        player.init_rnn()
    task._tar_time_total[:] = args.eval_steps+1
    task._target_bounce_pos[:] = torch.tensor(RETURN_TARGETS[args.eval_target],device=task.device)
    task._compute_observations()
    obs = player.obs_to_torch(task.obs_buf.to(player.device))
    cumulative,closest,contact_step = 0.,None,None
    metrics,states,trail,physics_samples = [],[],[],[]
    contact_history = []
    registered_total = 0
    last_registered = None
    viewer = None
    if getattr(physics, 'viewer', None) is not None:
        from vid2player.utils.controller_viewer import EvaluationViewer
        viewer = EvaluationViewer(physics, fps, gymapi)
        physics._evaluation_viewer_active = True
    video_frames = []
    end_reason = 'step_limit'
    bounds_weight = player.config.get('bounds_loss_coef',0.) or 0.
    aux_weight = task.cfg_v2p.get('aux_loss_specs',{}).get('dof_res',0.)
    writer = imageio.get_writer(str(output/'video.mp4'),fps=fps,codec='libx264',quality=7,macro_block_size=16)
    try:
        for step in range(args.eval_steps):
            if viewer is not None and not viewer.wait_for_step():
                end_reason = 'viewer_closed'
                break
            physics._record_racket_diagnostics = True
            physics._racket_diagnostic_samples = []
            action = player.get_action(obs,is_determenistic=True)
            means = _cpu(action)[0]
            bounds_loss = float(np.square(np.maximum(np.abs(means)-1,0)).sum())
            residual = means[task._num_mvae_action:task._num_mvae_action+task._num_res_dof_action]
            aux_loss = float(np.square(residual).sum())
            obs,reward,done,info = player.env_step(player.env,action)
            snapshot = racket_ball_snapshot(physics)
            snapshot.update(racket_geometry(snapshot, com_local, normal_local))
            current_samples = []
            for interval, sample in enumerate(physics._racket_diagnostic_samples):
                for prefix in ('pre_', 'post_'):
                    geometry = racket_geometry({key: sample[prefix + key]
                                                for key in ('ball_state', 'racket_state')},
                                               com_local, normal_local)
                    sample.update({prefix + key: value for key, value in geometry.items()})
                current_samples.append({'control_step': step+1, 'interval_in_control_step': interval,
                                        'time_start_s': step/fps + interval*physics.sim_params.dt,
                                        'time_end_s': step/fps + (interval+1)*physics.sim_params.dt,
                                        **{key: _cpu(value)[0].copy() for key, value in sample.items()}})
            physics_samples.extend(current_samples)
            bodies,ball,racket,normal,target,root = [ _cpu(value)[0] for value in
                [physics._rigid_body_pos,task._ball_pos,task._racket_pos,task._racket_normal,
                 task._target_bounce_pos,task._root_pos] ]
            value = _number(reward.reshape(-1)[0].item())
            if value is not None:
                cumulative += value
            distance = _number(np.linalg.norm(ball-racket))
            if distance is not None:
                closest = distance if closest is None else min(closest,distance)
            contact = bool(physics._has_racket_ball_contact[0].item())
            events = contact_interval_events(current_samples, step+1, 1/fps,
                                             physics.sim_params.dt, len(contact_history)+1)
            if contact and contact_step is None and not any(event['registered'] for event in events):
                # Legacy detectors have no interval-resolved acceptance evidence.
                events.append({'id': len(contact_history)+len(events)+1, 'control_step': step+1,
                               'physics_interval': None, 'time_start_s': step/fps,
                               'time_end_s': (step+1)/fps, 'registered': True,
                               'status': 'registered_control_step_only'})
            contact_history.extend(events)
            registered_total += sum(event['registered'] for event in events)
            for event in events:
                if event['registered']:
                    last_registered = event
            if contact and contact_step is None:
                contact_step = step+1
            finite = np.isfinite(bodies).all() and np.isfinite(ball).all()
            ended = bool(done.reshape(-1)[0].item()) or not finite
            if ended:
                outside = np.any(root[:2]<np.asarray(task.cfg_v2p['court_min'])) or np.any(root[:2]>np.asarray(task.cfg_v2p['court_max']))
                end_reason = 'nonfinite_state' if not finite else ('movement_boundary' if outside else 'episode_termination')
            components = {}
            if info.get('sub_rewards') is not None:
                components = dict(zip(info['sub_rewards_names'].split(','),
                                      [_number(x) for x in _cpu(info['sub_rewards'])[0]]))
            weights = getattr(task, '_reward_weights', task.cfg_v2p.get('reward_weights',{}))
            default_pos_weight = 1. if task.cfg_v2p.get('reward_type', 'return') == 'reach' else 0.
            weighted = {name:None if val is None else val*weights.get(
                            name[:-7], default_pos_weight if name == 'pos_reward' else 0.)
                        for name,val in components.items()}
            row = {'step':step+1,'time_s':(step+1)/fps,'reward':value,'cumulative_reward':cumulative,
                   **phase_metrics(task),
                   **interception_metrics(task),
                   **orientation_metrics(task),
                   'reward_components':components,'weighted_reward_components':weighted,
                   'aux_dof_res_loss':_number(aux_loss),'weighted_aux_dof_res_loss':_number(aux_weight*aux_loss),
                   'bounds_loss':_number(bounds_loss),'weighted_bounds_loss':_number(bounds_weight*bounds_loss),
                   'total_regularization_loss':_number(aux_weight*aux_loss+bounds_weight*bounds_loss),
                   'ball_racket_distance_m':distance,'has_contact':contact,
                   'registered_contacts_this_step':sum(event['registered'] for event in events),
                   'registered_contacts_total':registered_total,
                   'contact_evidence_intervals':len(events),
                   'last_registered_time_s':None if last_registered is None else last_registered['time_end_s'],
                   'estimated_in':bool(task._est_bounce_in[0].item()),
                   'root_xyz_m':[_number(x) for x in root], 'ball_xyz_m':[_number(x) for x in ball],
                   'terminated':ended}
            if 'interception_valid' in row:
                eta = row['interception_eta_at_action_s']
                row['interception_contact_error_s'] = None if contact_step != step+1 or eta is None else 1/fps - eta
            metrics.append(row)
            if viewer is not None:
                viewer.update_metrics(row, events, registered_total, len(contact_history), last_registered)
            states.append({'body_xyz':bodies,'ball_xyz':ball,'racket_xyz':racket,'policy_mean':means,
                           **{key: _cpu(value)[0].copy() for key, value in snapshot.items()}})
            trail.append(ball)
            dist_text = 'n/a' if distance is None else f'{distance:.3f}m'
            best_text = 'n/a' if closest is None else f'{closest:.3f}m'
            value_text = 'n/a' if value is None else f'{value:.4f}'
            lines = [f"{case['preset']} | {Path(args.eval_checkpoint).stem}",
                     f"Step {step+1} | {(step+1)/fps:.2f}s | reward {value_text} | total {cumulative:.3f}",
                     'Phase {} | target {:.3f} rad | factor {} | swing {}'.format(
                         'n/a' if row['phase_rad'] is None else f"{row['phase_rad']:.3f}",
                         row['phase_target_rad'],
                         'n/a' if row['phase_reward_factor'] is None else f"{row['phase_reward_factor']:.3f}",
                         row['swing_type']),
                     f"Ball-racket {dist_text} | best {best_text} | contact {'YES' if contact else 'NO'}",
                     f"Aux {aux_loss:.4f} | bounds {bounds_loss:.5f} | est-in {row['estimated_in']}"]
            if 'interception_valid' in row:
                eta = row['interception_eta_at_action_s']
                lines.append('Intercept {} | window {} | preset gate {:.2f}'.format(
                    'n/a' if eta is None else f'{eta:.2f}s',
                    'ON' if row['interception_window_active'] else 'off',row['racket_preset_gate']))
            frame_args = (bodies,ball,racket,normal,target,trail[-12:],lines)
            if viewer is not None:
                # Keep CPU video rendering/encoding off the interactive path.
                video_frames.append(frame_args)
            else:
                writer.append_data(np.asarray(renderer.render(*frame_args)))
            if ended:
                break
            task._reset_reaction_buf[:] = False
            obs = player.env_reset(torch.empty(0,dtype=torch.long,device=task.device))
    finally:
        physics._record_racket_diagnostics = False
        physics._racket_diagnostic_samples = []
        try:
            if viewer is not None:
                viewer.render()
                print('Saving evaluation video...')
                for frame_args in video_frames:
                    writer.append_data(np.asarray(renderer.render(*frame_args)))
        finally:
            physics._evaluation_viewer_active = False
            writer.close()
            temporary.cleanup()
    # One accompanying data file: actual motion and the paired launch/preview.
    source = np.load(case['source_file'],mmap_mode='r')
    report = {'fps':fps,'total_reward':cumulative,'steps':len(metrics),'contact_step':contact_step,
              'registered_contacts_total':registered_total, 'contact_evidence_intervals':contact_history,
              'contact_interval_definition':'Evidence-bearing gym.simulate intervals, not a count of distinct impacts; times bracket the interval. Later evidence may be ignored by the contact latch.',
              'min_ball_racket_distance_m':closest,'end_reason':end_reason,
              'loss_definitions':{'aux_dof_res_loss':'Squared residual action means, summed over elbow/wrist outputs.',
                                  'bounds_loss':'Squared excess of action means beyond +/-1, summed over actions.',
                                  'ppo_actor_loss':None,'ppo_critic_loss':None,
                                  'note':'Evaluation performs no PPO update: actor/critic training losses are not computed. Regularization losses are reported unweighted and weighted.'},
              'phase_definitions':{
                  'phase_rad':'MVAE prediction mapped to [0, 2*pi); radians, not elapsed time.',
                  'phase_target_rad':'Reach/return_curriculum: 3 if swing=-1, else pi. Return: 3 if swing>=2, else pi; return_w_estimate uses cycle swing type.',
                  'phase_error_rad':'phase_rad - phase_target_rad; no circular wrapping.',
                  'phase_reward_factor':'exp(-phase_scale * phase_error_rad**2); multiplies proximity shaping, not an additive reward. Reach reward is zero outside reaction; return proximity shaping becomes 1 after contact.',
                  'phase_enabled':'False means phase prediction is disabled; the recorded phase buffer is then a placeholder and phase_scale must be zero.'},
              'interception_definitions':{
                  'source':'Cached paired incoming launch preview, not an observation of the actor; estimate is approximate and stopped after contact, miss or excessive live-ball divergence.',
                  'interception_eta_at_action_s':'Predicted seconds remaining at the START of the recorded action; other phase/reward values are post-step.',
                  'interception_contact_error_s':'First detected contact step end minus predicted interception time; uncertainty is at least one control step.',
                  'racket_preset_gate':'Desired preset weight including decoded phase/swing gates; relative preset rotations are additionally smoothed and may have a decaying tail.',
                  'interception_swing_type':'Side-based diagnostic only; does not overwrite decoded swing classification.'},
              }
    columns = ['step','time_s','reward','cumulative_reward','aux_dof_res_loss',
               'weighted_aux_dof_res_loss','bounds_loss','weighted_bounds_loss',
               'total_regularization_loss','ball_racket_distance_m','has_contact','estimated_in','terminated']
    columns += ['phase_rad','phase_target_rad','phase_error_rad','phase_reward_factor',
                'phase_scale','swing_type','is_reaction','phase_enabled']
    columns += ['registered_contacts_this_step','registered_contacts_total',
                'contact_evidence_intervals','last_registered_time_s']
    columns += [key for key in (metrics[0] if metrics else {}) if key.startswith(('interception_', 'racket_'))]
    component_names = sorted({name for row in metrics for name in row['reward_components']})
    metric_values = [[np.nan if row[key] is None else row[key] for key in columns]+
                     [row['reward_components'].get(name,np.nan) for name in component_names]+
                     [row['weighted_reward_components'].get(name,np.nan) for name in component_names]
                     for row in metrics]
    metric_names = columns+['raw/'+name for name in component_names]+['weighted/'+name for name in component_names]
    np.savez_compressed(output/'rollout.npz',launch_row=np.asarray(source[case['source_row']]),
                        metrics=np.asarray(metric_values,dtype=float).reshape(-1,len(metric_names)),metric_names=np.asarray(metric_names),
                        diagnostics_metadata_json=np.asarray(json.dumps(diagnostics_metadata)),
                        **({'physics_' + key: np.stack([sample[key] for sample in physics_samples])
                            for key in physics_samples[0]} if physics_samples else {}),
                        **{key:np.stack([state[key] for state in states]) for key in (states[0] if states else {})})
    # Persist the standard diagnostics before exporting the secondary view, so
    # rendering errors cannot discard the completed evaluation's measurements.
    config_path = output/'evaluation_config.json'
    config = json.loads(config_path.read_text())
    config['evaluation_results'] = report
    config_path.write_text(json.dumps(config,indent=2,allow_nan=False)+'\n')
    save_metrics_plot(output/'metrics.png',metrics,fps)
    print('Saving slow-motion shot close-up...')
    try:
        orientation = getattr(task, '_racket_orientation', None)
        face_sign = (int(orientation.face_sign[0].item())
                     if orientation is not None and orientation.settings.face_mode == 'lateral' else 0)
        config['shot_closeup'] = closeup.export(
            output/'shot_closeup.mp4', physics_samples, contact_step, physics.dt,
            float(physics.sim_params.dt), task.cfg_v2p.get('righthand', True),
            metrics[contact_step-1]['swing_type'] if contact_step is not None else None,
            orientation_face_sign=face_sign)
    except Exception as error:
        config['shot_closeup'] = {'file': None, 'error': str(error), 'device': str(player.device)}
        config_path.write_text(json.dumps(config,indent=2,allow_nan=False)+'\n')
        raise RuntimeError(f'Shot close-up export failed on {player.device}; '
                           f'evaluation diagnostics are saved in {output}.') from error
    config_path.write_text(json.dumps(config,indent=2,allow_nan=False)+'\n')
    print('Saved single-ball evaluation:',output.resolve())
    print('Total reward {:.4f}; contact step {}'.format(cumulative,contact_step))
