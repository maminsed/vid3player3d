# High-level policy validation

From `vid2player3d`, run a fixed suite against an explicit high-level checkpoint:

```bash
python vid2player/run.py --validation --cfg usopen_train_stage_1/high_level_1 \
  --eval_checkpoint results/usopen_train_stage_1__high_level_1/models/high_level_1_best.pth \
  --rl_device cpu --sim_device cpu --pipeline cpu
```

For CUDA simulation and inference:

```bash
python vid2player/run.py --validation --cfg usopen_train_stage_1 \
  --eval_checkpoint /path/to/high_level.pth \
  --rl_device cuda:0 --sim_device cuda:0 --pipeline gpu
```

Use the config matching the checkpoint's architecture and motion VAE. Validation strictly loads the given checkpoint and its observation normalization; it never falls back to a different high-level policy. The frozen low-level controller and motion VAE still load from the config. No training or video rendering takes place.

Training, evaluation and validation use the same phase-dependent arm corrections by default, including learned residuals outside swing gates. Add `--env-flag legacy_eval_residual_gating` to restore the historical evaluation/validation-only suppression of those residuals. The flag leaves training behavior unchanged; the equivalent YAML setting is `env.vid2player.legacy_eval_residual_gating: true`. Existing checkpoints can therefore produce different evaluation results with the new default.

The default suite contains **199 attempts**, reported in three separate groups:

- **Random: 100 distinct incoming balls**, sampled uniformly without replacement from the full eligible training pool. Each gets one fixed return target, balanced 34/33/33 across left/center/right. This group supplies the headline contact/in/error metrics.
- **Quartile: 81 attempts**: left/center/right × low/mid/high (25th/50th/75th percentile incoming height), three distinct incoming rows per category, each tested against all three return targets.
- **Tail: 18 attempts**: left/center/right × 5th/95th percentile incoming height, one row per category, each tested against all three targets. These are robustness diagnostics, not part of the headline success rate.

`--validation_random_shots R` (default 100), `--validation_shots_per_preset N` (default 3), and `--validation_tail_shots_per_preset T` (default 1) give a total of `R + 27*N + 18*T`. Random and tail counts may be zero; quartile count must be positive. For a smaller smoke suite, use `--validation_random_shots 5 --validation_shots_per_preset 1 --validation_tail_shots_per_preset 0` (32 attempts). No validation videos are generated, and no reference checkpoint is needed.

`--validation_sample_seed` (default 123) fixes the random row selection and balanced target assignments independently of the rollout `--seed`. Keep it and the suite sizes fixed when comparing separate checkpoint reports. Random rows may also appear in the diagnostic groups: excluding those rows would bias the uniform sample. Within the random group all source rows are unique; diagnostic source rows are distinct across all quartile and tail presets.

`--eval_steps` limits each attempt (default 120 control steps); `--seed` defaults to 123. Every attempt fully resets the actor and recurrent policy state, with the same launch and initial motion pose across the three targets for a diagnostic incoming row. All slots use the same initial motion pose. Each batch seeds its RNG with its last real shot's seed. Recovery follows the config; timed ball relaunch is disabled. Early termination based on a missed ball or estimated return is disabled to observe outgoing flights. Physical and movement-boundary termination remains active.

Physics and both policies run in batches across independent IsaacGym environments. By default validation allocates up to **90 concurrent environments on CUDA**, or **8 on CPU**, capped at the suite size. Thus the default CUDA suite runs in three batches, each taking at most 120 physics/control calls. A smaller suite or larger explicit concurrency changes that batch count. This is vectorized simulation and inference in one process, with no Python worker threads or subprocesses. Actual speedup depends on hardware and simulator initialization costs.

Use `--validation_num_envs 32` to limit memory usage, or `--validation_num_envs 1` for sequential execution. For example:

```bash
python vid2player/run.py --validation --cfg usopen_train_stage_1 \
  --eval_checkpoint /path/to/high_level.pth --rl_device cuda:0 \
  --sim_device cuda:0 --pipeline gpu --validation_num_envs 32
```

Larger suites run in consecutive batches. Each batch advances until all its shots finish or the step cap is reached. Finished slots immediately stop contributing metrics; unused slots in the final batch are excluded. Slots with terminated/invalid states are reset before subsequent batched inference, while surviving shots keep their own flight and target. Results retain the original suite order. The chosen environment count and number of batches are saved in the config. Validation controls `numEnvs` with `--validation_num_envs`, independently of the training `--num_envs` setting.

Use the **same concurrency and seed** for checkpoint or CPU/CUDA comparisons. Configured stochastic recovery uses batched random draws; changing batch width can change those draws and floating-point physics/inference results. Bitwise equivalence between sequential and parallel runs is not guaranteed.

Protocol version 2 (`execution.protocol_version` in the saved config) resets all slots in one combined simulator call. Older validation used one reset call per slot between physics steps, which violates IsaacGym's GPU tensor setter contract: only the final slot's pending reset took effect. Those CUDA results can show balls near the actor creation origin and immediate movement-boundary failures in the other slots; rerun them. CPU results were unaffected by the deferred GPU setter bug. Reset-time random draws now use a batch, so stochastic recovery sequences can differ from older CPU runs too.

Protocol version 3 also reconstructs the racket's fixed attachment to the reset wrist before computing policy observations, and clears instantaneous bounce/contact events on ball reset. Previously only the 24 SMPL body poses were reset: the separate racket body retained its creation pose in the first batch and its previous shot's pose in later batches. That changed the first policy observation depending on batch width and shot order. This correction applies to controller actor resets during both training and evaluation. Existing checkpoints are preserved, but validation results from older protocols should be rerun.

Protocol version 4 changes the suite and report semantics. Heights are calculated once per run from **all eligible stored training rows**, using each preview's point nearest Y=-13 m; eligibility requires finite launch/preview data and a nearest point within 0.75 m of that plane. These are stored preview heights, not launch heights, apices, or live contact heights. No simulation is needed to calculate percentiles.

Quartile/tail presets use nearest trajectories from a deterministic sample of at most 8192 stored rows, minimizing `(x-requested_x)^2 + 4*(z-requested_height)^2`. Left/center/right still request X=-2/0/+2 m. Labels refer to **requested** intercepts: inspect actual preview intercepts and selection distances in the config to assess coverage. An insufficient pool raises an error. The random group samples the full eligible pool rather than the 8192-row diagnostic subset. This benchmark samples the configured training pool; it does not claim held-out validation.

Earlier protocols used fixed requested heights of 0.9/1.4 m and pooled all diagnostic shots into overall success rates. Their aggregate numbers are not directly comparable with protocol 4.

Each run creates exactly three files under `out/controller_validation/<config>_<checkpoint>_<timestamp>/` (or an unused `--eval_output` directory):

- `validation_config.json`: arguments, checkpoint, source dataset, exact shot suite, seeds, effective high-level/training config, and metric definitions.
- `metrics.png`: one nine-panel figure. Three quartile-only contact/in-rate/error heatmaps include sample counts; per-shot reward, closest distance, landing error, reward components and regularization plots show labeled group boundaries; termination counts use grouped bars. The headline reports random-only contact/in/unresolved counts and landing error with its observed-landing count. Quartile and tail rates are separate.
- `values.json`: overall and grouped summaries, per-shot outcomes, per-step rewards/components/losses/ball positions and the exact launch/preview rows. Values missing because contact/landing never occurred are JSON `null`. Body meshes and full skeleton trajectories are omitted to keep this modest in size.

`values.json` sets `summary.overall_group` to `random`; `summary.overall` and `summary.by_target` describe only random attempts. `summary.by_group` holds separate random/quartile/tail aggregates, and `summary.total_attempts` counts the whole suite. Preset summaries describe diagnostic groups. Disabled groups have zero counts and null rates/errors.

`values.json` stores both raw and weighted reward components per step. Summary reward-component and regularization values are mean **per-shot totals**. Episode reward totals can reflect different durations because shots stop at the first measured landing, a physical termination or the step cap.

Contact rate and measured return-in rate divide by **all attempts within the reported group or category**. A measured return requires the first ground bounce in a later control step than contact; incoming and same-step ambiguous bounces are excluded. A landing is in when `-4.11 < x < 4.11` and `0 < y < 11.89`. This verifies landing location, not net clearance. Contact without an observed landing is separately counted as unresolved and is not counted as in. Landing-to-target error uses XY Euclidean distance over observed first landings, including out landings; missing landings are excluded. Estimated return-in is reported separately in the numeric summaries and per-step values.

Regularization uses the policy's mean actions: squared elbow/wrist residuals and squared excess beyond action bounds ±1, with configured weights. PPO actor/critic training losses are not computed during inference.

CPU checks without IsaacGym:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=. python -m unittest vid2player.tests.test_controller_validation
```

For faster small CPU batches, consider `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` when running validation. CPU and CUDA run the same suite and metric code; numerical physics differences between devices can change outcomes.
