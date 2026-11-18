import torch
import logging
import os
import numpy as np
import time
import joblib

from scipy.spatial.transform import Rotation as sRot

from rl_games.algos_torch import torch_ext
from rl_games.algos_torch.players import rescale_actions, unsqueeze_obs
from rl_games.common.player import BasePlayer

import embodied_pose.learning.common_player as common_player


logger = logging.getLogger(__name__)


class ImitatorPlayer(common_player.CommonPlayer):
    def __init__(self, config):
        logger.debug("\nInitializing ImitatorPlayer...")
        BasePlayer.__init__(self, config)
        self.args = config['args']
        self.task = self.env.task
        self.horizon_length = config['horizon_length']
        self.num_actors = config['num_actors']
        self.network = config['network']
        self.network_path = config['network_path']
        
        logger.debug("Setting up action space...")
        self._setup_action_space()
        self.mask = [False]

        self.clip_actions = False

        self.normalize_input = self.config['normalize_input']
        
        logger.debug("Building network configuration...")
        net_config = self._build_net_config()
        logger.debug(f"Network config: {net_config}")
        
        logger.debug("Building network...")
        self._build_net(net_config)
        logger.debug("Network built")

        self.task.register_model(self.model)

        pretrained_model_cp = config.get('pretrained_model_cp', None)
        if self.args.checkpoint == 'base' and pretrained_model_cp is not None and not config.get('load_checkpoint', False):
            logger.debug(f"\nLoading pretrained model from: {pretrained_model_cp}")
            if type(pretrained_model_cp) is list:
                for cp in pretrained_model_cp:
                    self.load_pretrained(cp)
            else:
                self.load_pretrained(pretrained_model_cp)
        else:
            logger.debug(f"Not loading pretrained model from: {pretrained_model_cp}")

        # Export dataset is optional - only initialize if explicitly requested
        logger.debug(f"DEBUG: Full task cfg keys: {list(self.env.task.cfg.keys())}")
        logger.debug(f"DEBUG: env cfg keys: {list(self.env.task.cfg.get('env', {}).keys())}")
        
        # Check both locations for the export_dataset flag
        self._export_dataset = self.env.task.cfg.get('export_dataset', False)
        if not self._export_dataset:
            self._export_dataset = self.env.task.cfg.get('env', {}).get('export_dataset', False)
        
        logger.debug(f"DEBUG: export_dataset flag = {self._export_dataset}")
        self.motion_export_data = None
        if self._export_dataset:
            logger.debug("Motion export enabled - will collect motion data during simulation")
            self.motion_export_data = {
                'pose_aa': [],
                'trans_orig': [],
                'reference_times': []
            }
        else:
            logger.debug("Motion export disabled - no data will be collected")

        logger.debug("ImitatorPlayer initialization complete")

    def restore(self, cp_name):
        logger.debug(f"\nRestoring checkpoint: {cp_name}")
        if cp_name is not None and cp_name != "base":
            if os.path.isfile(cp_name) or cp_name.endswith('.pth') or os.path.sep in cp_name:
                self.load_pretrained(cp_name)
                return
            cp_path = os.path.join(self.network_path, f"{self.config['name']}_{cp_name}.pth")
            logger.debug(f"Loading checkpoint from: {cp_path}")
            checkpoint = torch.load(cp_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model'])
            if self.normalize_input:
                self.running_mean_std.load_state_dict(checkpoint['running_mean_std'])
            logger.debug("Checkpoint loaded successfully")
        else:
            logger.debug('No checkpoint provided.')

    def load_pretrained(self, cp_path):
        logger.debug(f"\nLoading pretrained model from: {cp_path}")
        checkpoint = torch.load(cp_path, map_location=self.device)

        if 'pytorch-lightning_version' in checkpoint:
            model_state_dict = self.model.a2c_network.state_dict()
            logger.debug('loading model from Lighting checkpoint...')
            logger.debug('%s %s', 'Shared keys in model and lightning checkpoint:', [key for key in checkpoint['state_dict'] if key in model_state_dict])
            logger.debug('%s %s', 'Lightning keys not found in current model:', [key for key in checkpoint['state_dict'] if key not in model_state_dict])
            logger.debug('%s %s', 'Keys not found in lightning checkpoint:', [key for key in model_state_dict if key not in checkpoint['state_dict']])
            self.model.a2c_network.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            model_state_dict = self.model.state_dict()
            missing_checkpoint_keys = [key for key in model_state_dict if key not in checkpoint['model']]
            logger.debug('loading model from EmbodyPose checkpoint...')
            logger.debug('%s %s', 'Shared keys in model and checkpoint:', [key for key in model_state_dict if key in checkpoint['model']])
            logger.debug('%s %s', 'Keys not found in current model:', [key for key in checkpoint['model'] if key not in model_state_dict])
            logger.debug('%s %s', 'Keys not found in checkpoint:', missing_checkpoint_keys)

            discard_pretrained_sigma = self.config.get('discard_pretrained_sigma', False)
            if discard_pretrained_sigma:
                checkpoint_keys = list(checkpoint['model'])
                for key in checkpoint_keys:
                    if 'sigma' in key:
                        checkpoint['model'].pop(key)

            self.set_weights(checkpoint)

            load_rlgame_norm = len([key for key in missing_checkpoint_keys if 'running_obs' in key]) > 0
            if load_rlgame_norm:
                if 'running_mean_std' in checkpoint:
                    logger.debug('loading running_obs from rl game running_mean_std')
                    self.model.a2c_network.running_obs.n = checkpoint['running_mean_std']['count'].long()
                    self.model.a2c_network.running_obs.mean[:] = checkpoint['running_mean_std']['running_mean'].float()
                    self.model.a2c_network.running_obs.var[:] = checkpoint['running_mean_std']['running_var'].float()
                    self.model.a2c_network.running_obs.std[:] = torch.sqrt(self.model.a2c_network.running_obs.var)
                elif 'a2c_network.running_obs.running_mean' in checkpoint['model']:
                    logger.debug('loading running_obs from rl game in model')
                    obs_len = checkpoint['model']['a2c_network.running_obs.running_mean'].shape[0]
                    self.model.a2c_network.running_obs.n = checkpoint['model']['a2c_network.running_obs.count'].long()
                    self.model.a2c_network.running_obs.mean[:obs_len] = checkpoint['model']['a2c_network.running_obs.running_mean'].float()
                    self.model.a2c_network.running_obs.var[:obs_len] = checkpoint['model']['a2c_network.running_obs.running_var'].float()
                    self.model.a2c_network.running_obs.std[:obs_len] = torch.sqrt(self.model.a2c_network.running_obs.var[:obs_len])

    def set_weights(self, weights):
        if hasattr(self.model, 'load_weights'):
            self.model.load_weights(weights['model'])
        else:
            self.model.load_state_dict(weights['model'], strict=False)
        
        if self.normalize_input:
            self.running_mean_std.load_state_dict(weights['running_mean_std'])

    def _build_net_config(self):
        obs_shape = torch_ext.shape_whc_to_cwh(self.obs_shape)
        config = {
            'actions_num' : self.actions_num,
            'input_shape' : obs_shape,
            'num_seqs' : self.num_actors,
            'smpl_rest_joints': self.task.smpl_rest_joints,
            'smpl_parents': self.task.smpl_parents,
            'smpl_children': self.task.smpl_children
        }
        if hasattr(self.task, 'num_con_planes'):
            config['num_con_planes'] = self.task.num_con_planes
            config['num_con_bodies'] = self.task.num_con_bodies
        return config

    def get_action_values(self, obs):
        processed_obs = self._preproc_obs(obs['obs'])
        self.model.eval()
        input_dict = {
            'is_train': False,
            'prev_actions': None, 
            'obs' : processed_obs,
            'rnn_states' : self.rnn_states,
            't': obs['t']
        }

        with torch.no_grad():
            res_dict = self.model(input_dict)
            if self.has_central_value:
                states = obs['states']
                input_dict = {
                    'is_train': False,
                    'states' : states,
                }
                value = self.get_central_value(input_dict)
                res_dict['values'] = value
        if self.normalize_value:
            res_dict['values'] = self.value_mean_std(res_dict['values'], True)
        return res_dict

    def get_action(self, obs_dict, is_determenistic = False):
        logger.debug("\nGetting action:")
        obs = obs_dict['obs']
        if self.has_batch_dimension == False:
            obs = unsqueeze_obs(obs)
        obs = self._preproc_obs(obs)
        logger.debug(f"Processed obs shape: {obs.shape}")
        
        input_dict = {
            'is_train': False,
            'prev_actions': None, 
            'obs' : obs,
            't': obs_dict['t'],
            'global_t_offset': obs_dict['global_t_offset'],
            'rnn_states' : self.states
        }
        logger.debug("Running model inference...")
        with torch.no_grad():
            res_dict = self.model(input_dict)
        mu = res_dict['mus']
        action = res_dict['actions']
        self.states = res_dict['rnn_states']
        if is_determenistic:
            current_action = mu
        else:
            current_action = action
        if self.has_batch_dimension == False:
            current_action = torch.squeeze(current_action.detach())

        logger.debug(f"Action shape: {current_action.shape}")
        if self.clip_actions:
            return rescale_actions(self.actions_low, self.actions_high, torch.clamp(current_action, -1.0, 1.0))
        else:
            return current_action

    def env_step(self, env, actions):
        logger.debug("\nEnvironment step details:")
        if not self.is_tensor_obses:
            actions = actions.cpu().numpy()
            logger.debug(f"Actions shape: {actions.shape}")
        else:
            logger.debug(f"Actions shape: {actions.shape}, device: {actions.device}")
            
        logger.debug("Calling env.step()...")
        obs, rewards, dones, infos = env.step(actions)
        logger.debug(f"Environment returned:")
        logger.debug(f"Obs shape: {obs.shape if hasattr(obs, 'shape') else 'No shape'}")
        logger.debug(f"Rewards shape: {rewards.shape if hasattr(rewards, 'shape') else 'No shape'}")
        logger.debug(f"Dones shape: {dones.shape if hasattr(dones, 'shape') else 'No shape'}")
        logger.debug(f"Info keys: {infos.keys() if isinstance(infos, dict) else 'No info dict'}")
        
        if logger.isEnabledFor(logging.DEBUG) and isinstance(infos, dict):
            if 'terminate' in infos:
                logger.debug(f"Terminate flags: {infos['terminate']}")
            if 'sub_rewards' in infos:
                logger.debug("Sub rewards:")
                for i, (name, value) in enumerate(zip(infos['sub_rewards_names'].split(','), infos['sub_rewards'])):
                    logger.debug(f"  {name}: {value}")

        if hasattr(obs, 'dtype') and obs.dtype == np.float64:
            obs = np.float32(obs)
        if self.value_size > 1:
            rewards = rewards[0]
        if self.is_tensor_obses:
            obs_dict = {'obs': obs}
            return obs_dict, rewards.to(self.device), dones.to(self.device), infos
        else:
            if np.isscalar(dones):
                rewards = np.expand_dims(np.asarray(rewards), 0)
                dones = np.expand_dims(np.asarray(dones), 0)
            return self.obs_to_torch(obs), torch.from_numpy(rewards), torch.from_numpy(dones), infos

    def _reset_motion_export_data(self):
        self.motion_export_data = {
            'pose_aa': [],
            'trans_orig': [],
            'reference_times': []
        }

    def _get_export_motion_ids(self):
        if hasattr(self.args, 'motion_id') and self.args.motion_id is not None and self.args.motion_id >= 0:
            return [int(self.args.motion_id)]
        return list(range(self.task._motion_lib.num_motions()))

    def _get_export_env_map(self):
        env_map = {}
        if hasattr(self.task, '_reset_ref_motion_ids'):
            motion_ids = self.task._reset_ref_motion_ids.detach().cpu().numpy()
            for env_id, motion_id in enumerate(motion_ids):
                env_map.setdefault(int(motion_id), int(env_id))
        return env_map

    def _prepare_export_motion(self, motion_id, env_id):
        self.task._reset_ref_motion_ids[env_id] = motion_id
        if hasattr(self.task, '_reset_ref_motion_bodies'):
            self.task._reset_ref_motion_bodies[env_id] = (
                self.task._motion_lib._motion_bodies[motion_id].to(self.device)
            )

        return self.env_reset()

    def _get_export_rollout_steps(self, motion_id):
        rollout_steps = self.max_steps
        if hasattr(self.task._motion_lib, '_motion_num_frames'):
            motion_frames = int(self.task._motion_lib._motion_num_frames[motion_id].item())
            rollout_steps = min(rollout_steps, motion_frames)
        return max(1, rollout_steps)

    def _reset_done_background_envs(self, done, export_env_id):
        done_env_ids = done.nonzero(as_tuple=False).view(-1)
        if done_env_ids.numel() == 0:
            return None

        reset_env_ids = done_env_ids[done_env_ids != export_env_id]
        if reset_env_ids.numel() == 0:
            return None

        logger.debug(f"Resetting {reset_env_ids.numel()} completed background env(s): {reset_env_ids.detach().cpu().tolist()}")
        if self.is_rnn and self.states is not None:
            for state in self.states:
                state[:, reset_env_ids, :] = 0.0

        return self.env_reset(reset_env_ids)

    def _run_export_dataset(self):
        logger.debug("\nStarting deterministic export over motion library...")
        motion_ids = self._get_export_motion_ids()
        export_env_map = self._get_export_env_map()
        logger.debug(f"Exporting {len(motion_ids)} motion(s): {motion_ids}")

        missing_motion_ids = [motion_id for motion_id in motion_ids if motion_id not in export_env_map]
        if missing_motion_ids:
            logger.warning("Some motion ids were not assigned their own env at sim creation.")
            logger.warning(f"Missing env ids for motions: {missing_motion_ids}")
            logger.warning("Falling back to env 0 for those motions; leave --num_envs unset or set it >= num motions for best exports.")

        render = self.render_env
        is_determenistic = self.is_determenistic
        has_masks = False
        has_masks_func = getattr(self.env, "has_action_mask", None) is not None
        if has_masks_func:
            has_masks = self.env.has_action_mask()

        from embodied_pose.utils.export_report import ExportEvaluationReport

        export_dir = os.path.join("exports", self.config['name'])
        with ExportEvaluationReport(export_dir) as report:
            logger.info("Exporting %d motion(s); metrics: %s", len(motion_ids), report.path)
            self._export_motions(motion_ids, export_env_map, has_masks, is_determenistic, render, report)
        logger.info("Export complete. Metrics: %s", report.path)

    def _export_motions(self, motion_ids, export_env_map, has_masks, is_determenistic, render, report):
        from embodied_pose.utils.export_report import ExportMotionMetrics

        for export_idx, motion_id in enumerate(motion_ids):
            export_env_id = export_env_map.get(motion_id, 0)
            rollout_steps = self._get_export_rollout_steps(motion_id)
            logger.debug("\n" + "="*60)
            logger.info(f"Exporting motion {motion_id} ({export_idx + 1}/{len(motion_ids)}) from env {export_env_id}")
            logger.debug(f"Rollout steps: {rollout_steps}")
            logger.debug("="*60)

            self._reset_motion_export_data()
            obs_dict = self._prepare_export_motion(motion_id, export_env_id)
            self.get_batch_size(obs_dict['obs'], 1)
            metrics = ExportMotionMetrics(self.task, motion_id, export_env_id, rollout_steps)

            if self.is_rnn:
                self.init_rnn()

            logger.debug("Initializing visualization...")
            self.task.render_vis(init=True)

            for n in range(rollout_steps):
                logger.debug(f"\nExport step {n}/{rollout_steps} for motion {motion_id}")
                t = n % self.task.context_length
                if n > 0 and t == 0:
                    logger.debug("Resetting context...")
                    self.task._init_context(self.task._reset_ref_motion_ids, self.task._cur_ref_motion_times)

                obs_dict['t'] = t
                obs_dict['global_t_offset'] = n - t
                if has_masks:
                    masks = self.env.get_action_mask()
                    action = self.get_masked_action(obs_dict, masks, is_determenistic)
                else:
                    action = self.get_action(obs_dict, is_determenistic)

                obs_dict, reward, done, info = self.env_step(self.env, action)
                metrics.append(reward, done, info)
                self.task.render_vis()
                self._post_step(info)
                self._collect_motion_data(env_id=export_env_id)

                if render:
                    self.env.render(sync_frame_time=True)

                if bool(done[export_env_id].item()):
                    logger.debug(f"Motion {motion_id} terminated at export step {n}")
                    break

                reset_obs_dict = self._reset_done_background_envs(done, export_env_id)
                if reset_obs_dict is not None:
                    obs_dict = reset_obs_dict

            export_file = self._save_motion_data(motion_id=motion_id, env_id=export_env_id)
            row = metrics.summary(export_file)
            report.append(row)
            logger.info("Saved %s: %d frames, reward %.3f (mean %.3f), %s",
                        row['export_file'], row['frames_exported'], row['total_reward'],
                        row['mean_reward'], row['stop_reason'])

        logger.debug("\nExport complete.")
        return

    def run(self):
        from embodied_pose.utils.evaluation_report import EvaluationReport
        self.evaluation_report = None
        if self.task.cfg['env'].get('evaluation_dir') and not self._export_dataset:
            self.evaluation_report = EvaluationReport(self.task)
        status = 'interrupted_or_error'
        try:
            result = self._run_with_report()
            status = 'completed'
            return result
        finally:
            if self.evaluation_report is not None:
                self.evaluation_report.close(status)

    def _run_with_report(self):
        logger.debug("\nStarting ImitatorPlayer.run()...")
        if self._export_dataset and self.motion_export_data is not None:
            return self._run_export_dataset()

        n_games = self.games_num
        render = self.render_env
        n_game_life = self.n_game_life
        is_determenistic = self.is_determenistic
        sum_rewards = 0
        sum_steps = 0
        sum_game_res = 0
        n_games = n_games * n_game_life
        games_played = 0
        has_masks = False
        has_masks_func = getattr(self.env, "has_action_mask", None) is not None

        logger.debug(f"Initial parameters:")
        logger.debug(f"n_games: {n_games}")
        logger.debug(f"n_game_life: {n_game_life}")
        logger.debug(f"max_steps: {self.max_steps}")

        op_agent = getattr(self.env, "create_agent", None)
        if op_agent:
            agent_inited = True

        if has_masks_func:
            has_masks = self.env.has_action_mask()

        need_init_rnn = self.is_rnn
        for game_idx in range(n_games):
            logger.debug(f"\nStarting new game iteration ({game_idx + 1}/{n_games})...")
            if games_played >= n_games:
                logger.debug("Games played reached limit, but continuing for debug...")
                break  # Disabled for debug

            # Resample motion for new game
            if hasattr(self.task, '_motion_lib') and hasattr(self.task, '_reset_ref_motion_ids'):
                weights_from_length = self.task.cfg['env'].get('motion_weights_from_length', False)
                new_motion_ids = self.task._motion_lib.sample_motions(1, weights_from_lenth=weights_from_length)
                self.task._reset_ref_motion_ids[:] = new_motion_ids
                logger.debug(f"Resampled motion_ids: {self.task._reset_ref_motion_ids}")

            obs_dict = self.env_reset()
            batch_size = 1
            batch_size = self.get_batch_size(obs_dict['obs'], batch_size)
            logger.debug(f"Batch size: {batch_size}")

            if need_init_rnn:
                logger.debug("Initializing RNN...")
                self.init_rnn()
                need_init_rnn = False

            cr = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
            steps = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

            print_game_res = False

            done_indices = []

            logger.debug("Initializing visualization...")
            self.task.render_vis(init=True)

            prev_dones = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

            for n in range(self.max_steps):
                logger.debug(f"\nStep {n}/{self.max_steps}")
                t = n % self.task.context_length
                if n > 0 and t == 0:
                    logger.debug("Resetting context...")
                    self.task._init_context(self.task._reset_ref_motion_ids, self.task._cur_ref_motion_times)
                
                obs_dict['t'] = t
                obs_dict['global_t_offset'] = n - t
                if has_masks:
                    masks = self.env.get_action_mask()
                    action = self.get_masked_action(obs_dict, masks, is_determenistic)
                else:
                    action = self.get_action(obs_dict, is_determenistic)

                logger.debug("Stepping environment...")
                obs_dict, r, done, info = self.env_step(self.env, action)
                if self.evaluation_report is not None:
                    self.evaluation_report.append(game_idx, n + 1, r, done, info)
                logger.debug(f"Reward: {r}, Done: {done}")

                cr += r
                steps += 1

                logger.debug("Rendering visualization...")
                self.task.render_vis()
  
                self._post_step(info)

                # Only collect motion data if export is enabled
                if self._export_dataset and self.motion_export_data is not None:
                    logger.debug(f"DEBUG: Collecting motion data frame {len(self.motion_export_data['pose_aa'])}")
                    self._collect_motion_data()

                if render:
                    self.env.render(sync_frame_time=True)

                step_dones = done * (1 - prev_dones)
                all_done_indices = step_dones.nonzero(as_tuple=False)
                done_indices = all_done_indices[::self.num_agents]
                done_count = len(done_indices)
                games_played += done_count

                if done_count > 0:
                    logger.debug(f"Done count: {done_count}")
                    if self.is_rnn:
                        for s in self.states:
                            s[:,all_done_indices,:] = s[:,all_done_indices,:] * 0.0

                    cur_rewards = cr[done_indices].sum().item()
                    cur_steps = steps[done_indices].sum().item()

                    cr = cr * (1.0 - done.float())
                    steps = steps * (1.0 - done.float())
                    sum_rewards += cur_rewards
                    sum_steps += cur_steps

                    game_res = 0.0
                    if isinstance(info, dict):
                        if 'battle_won' in info:
                            print_game_res = True
                            game_res = info.get('battle_won', 0.5)
                        if 'scores' in info:
                            print_game_res = True
                            game_res = info.get('scores', 0.5)
                    if self.print_stats:
                        if print_game_res:
                            logger.info('%s %s %s %s %s %s', 'reward:', cur_rewards/done_count, 'steps:', cur_steps/done_count, 'w:', game_res)
                        else:
                            logger.info('%s %s %s %s', 'reward:', cur_rewards/done_count, 'steps:', cur_steps/done_count)

                    sum_game_res += game_res
                    if batch_size//self.num_agents == 1 or games_played >= n_games:
                        logger.debug("Breaking due to batch size or games played, but continuing for debug...")
                        logger.debug(f"debug: 383: n_games: {n_games} games_played: {games_played}")
                        break  # Disabled for debug
                
                done_indices = done_indices[:, 0]

                prev_dones = done.clone()
                if done[0]:
                    logger.debug("Environment signaled done, but continuing for debug...")
                    break  # Disabled for debug

        logger.debug("\nFinal statistics:")
        logger.info(f"Total rewards: {sum_rewards}")
        if print_game_res:
            logger.info('%s %s %s %s %s %s', 'av reward:', sum_rewards / games_played * n_game_life, 'av steps:', sum_steps / games_played * n_game_life, 'winrate:', sum_game_res / games_played * n_game_life)
        else:
            logger.info('%s %s %s %s', 'av reward:', sum_rewards / games_played * n_game_life, 'av steps:', sum_steps / games_played * n_game_life)

        # Only save motion data if export is enabled
        if self._export_dataset and self.motion_export_data is not None:
            logger.debug(f"DEBUG: About to save motion data with {len(self.motion_export_data['pose_aa'])} frames")
            self._save_motion_data()
        else:
            logger.debug(f"DEBUG: Not saving motion data - export_dataset={self._export_dataset}, motion_export_data is None={self.motion_export_data is None}")

        return

    def _collect_motion_data(self, env_id=0):
        
        root_state = self.env.task._humanoid_root_states[env_id]
        root_pos = root_state[0:3].cpu().numpy()
        root_rot_quat = root_state[3:7].cpu().numpy()
        
        dof_pos = self.env.task._dof_pos[env_id].cpu().numpy()
        
        # Get motion ID for this environment
        motion_id = self.env.task._reset_ref_motion_ids[env_id]
        
        # Get the skeleton information from the first motion (they should all have the same skeleton)
        # We'll use the motion library's internal data to get the skeleton
        motion_lib = self.env.task._motion_lib
        
        # Get the names of the simulated DOFs
        sim_dof_names = self.env.task.dof_names

        # Use standard SMPL joint names (these are the same across all SMPL models)
        smpl_joint_names = [
            'Pelvis', 'L_Hip', 'L_Knee', 'L_Ankle', 'L_Toe', 'R_Hip', 'R_Knee',
            'R_Ankle', 'R_Toe', 'Torso', 'Spine', 'Chest', 'Neck', 'Head', 'L_Thorax',
            'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand', 'R_Thorax', 'R_Shoulder',
            'R_Elbow', 'R_Wrist', 'R_Hand'
        ]

        # Initialize full pose with zeros
        num_smpl_joints = len(smpl_joint_names)
        full_pose_aa_new = np.zeros((num_smpl_joints, 3))

        # Convert simulated root rotation quaternion to axis-angle
        root_rot_aa = sRot.from_quat(root_rot_quat).as_rotvec()
        full_pose_aa_new[0] = root_rot_aa
        
        # Let's build a mapping from smpl joint name to its dof indices
        dof_map = {}
        for i, dof_name in enumerate(sim_dof_names):
            parts = dof_name.split('_')
            joint_name = '_'.join(parts[:-1])
            if joint_name not in dof_map:
                dof_map[joint_name] = {}
            axis = parts[-1]
            dof_map[joint_name][axis] = i
        
        # Now fill the full pose array
        for i, joint_name in enumerate(smpl_joint_names):
            if i == 0: continue # Skip root
            if joint_name in dof_map:
                axis_vals = np.zeros(3)
                if 'x' in dof_map[joint_name]: axis_vals[0] = dof_pos[dof_map[joint_name]['x']]
                if 'y' in dof_map[joint_name]: axis_vals[1] = dof_pos[dof_map[joint_name]['y']]
                if 'z' in dof_map[joint_name]: axis_vals[2] = dof_pos[dof_map[joint_name]['z']]
                full_pose_aa_new[i] = axis_vals

        self.motion_export_data['pose_aa'].append(full_pose_aa_new.flatten())
        self.motion_export_data['trans_orig'].append(root_pos)
        self.motion_export_data['reference_times'].append(
            float(self.env.task._cur_ref_motion_times[env_id].item()))

    def _save_motion_data(self, motion_id=None, env_id=0):
        logger.debug("\n" + "="*60)
        logger.debug("SAVING EXPORTED MOTION DATA")
        logger.debug("="*60)
        
        if motion_id is None:
            motion_id = self.env.task._reset_ref_motion_ids[env_id].item()
        
        # Get metadata from the motion library
        motion_lib = self.env.task._motion_lib
        
        # Get fps from the motion library
        fps = 30.0  # Default
        if hasattr(motion_lib, '_motion_fps') and motion_lib._motion_fps is not None:
            try:
                fps = motion_lib._motion_fps[motion_id].item()
            except:
                pass
        
        # Get betas from the motion lib's motion data
        betas = np.zeros(10) # Default
        gender = 'neutral'  # Default
        
        # Try to get metadata from motion_bodies if available
        if hasattr(motion_lib, '_motion_bodies') and motion_lib._motion_bodies is not None:
            try:
                motion_body = motion_lib._motion_bodies[motion_id].cpu().numpy()
                if len(motion_body) >= 11:  # Should have at least 11 values (gender + 10 betas)
                    betas = motion_body[1:11]  # Skip gender, take betas
            except:
                pass
        
        # Try to get gender from motion_bodies if available
        if hasattr(motion_lib, '_motion_bodies') and motion_lib._motion_bodies is not None:
            try:
                motion_body = motion_lib._motion_bodies[motion_id].cpu().numpy()
                if len(motion_body) > 0:
                    gender_val = motion_body[0]
                    if gender_val == 0:
                        gender = 'neutral'
                    elif gender_val == 1:
                        gender = 'male'
                    elif gender_val == 2:
                        gender = 'female'
            except:
                pass

        # Sequence names preserve the original inputs across merged library shards.
        source_names = getattr(motion_lib, '_motion_seq_names', None)
        if source_names is None or len(source_names) != motion_lib.num_motions():
            source_names = getattr(motion_lib, '_motion_files', None)
        if source_names is None or len(source_names) != motion_lib.num_motions():
            raise ValueError('Motion library is missing source names for export filenames')
        source_name = os.path.basename(os.fsdecode(source_names[motion_id]))
        stem, ext = os.path.splitext(source_name)
        # Sequence names can be extensionless while containing dots (e.g. "vs.").
        if ext.lower() in {'.pk', '.pkl', '.npy', '.npz', '.pt', '.pth'}:
            source_name = stem

        export_dir = os.path.join("exports", self.config['name'])
        os.makedirs(export_dir, exist_ok=True)

        from embodied_pose.utils.handedness import attach_metadata
        hand_metadata = attach_metadata(motion_lib)[motion_id]
        output_data = {
            'handedness_metadata': hand_metadata,
            'pose_aa': np.array(self.motion_export_data['pose_aa']),
            'trans_orig': np.array(self.motion_export_data['trans_orig']),
            'beta': betas,
            'gender': gender,
            'fps': fps,
            'reference_times': np.asarray(self.motion_export_data['reference_times'], dtype=np.float64),
            'export_fps': 1.0 / self.env.task.dt,
        }

        filename = f"{source_name}.pk"
        full_path = os.path.join(export_dir, filename)
        
        joblib.dump({f"demo_export_{motion_id}": output_data}, full_path)
        
        logger.debug("Motion data exported: %s (%d frames, motion %d, env %d, %s, %.2f FPS)",
                     os.path.abspath(full_path), len(self.motion_export_data['pose_aa']),
                     motion_id, env_id, gender, fps)
        return full_path
