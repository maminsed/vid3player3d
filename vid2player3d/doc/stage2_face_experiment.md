# Stage 2 negative-face experiment

From `vid2player3d`, run:

```bash
PYTHONPATH=..:. python vid2player/run.py --cfg usopen_train_stage_2/high_level_2_11 --headless
```

`high_level_2_11` loads the numbered `2_8` epoch-2000 checkpoint with a fresh
optimizer, retaining policy/value weights, normalization and learned sigma.
It runs epochs 2001–2200 and saves numbered checkpoints every 25 epochs.
The YAML explicitly carries over `2_8`'s reward settings and schedules, with
`wrong_face_scale: -0.5` as the only reward change. Schedules continue at epoch
2000 rather than restarting. At that point net and target weights are 1,
orientation is 0.1, and all other weights are zero. Those are the endpoints of
`2_8`'s schedules, so they remain unchanged over epochs 2001–2200.

Orientation retains `2_8`'s combined preparation-and-impact behavior. The raw
impact budget is 0.5: the maximum weighted correct-face impact bonus is +0.05,
and a fully aligned wrong-face contact receives -0.025. Preparation retains
its existing half-budget and now also uses the negative wrong-face multiplier.
The optional independent preparation weight is not enabled.

The optimizer is fresh, so this preserves the source reward objective except
for the penalty, rather than restoring the complete optimizer state.

## Starting epoch

`params.config.startEpoch` is an optional nonnegative integer, defaulting to 0.
It counts **completed** epochs. A weights-only branch sets its epoch counter
to this value and its frame counter to `startEpoch * numEnvs * horizon_length`.
Thus TensorBoard steps, checkpoint numbering, reward schedules and the
absolute `max_epochs` endpoint all use the shifted clock. Keep environment
count and horizon unchanged when aligning frame axes with the source run.

This does not restore optimizer state or infer the epoch from the checkpoint
filename. Full `--resume` restores the saved counters and optimizer and ignores
`startEpoch`; no additional offset is applied. `max_epochs` must exceed
`startEpoch` for a new run.

## Independently weighting preparation and impact (opt-in)

The experiment YAML deliberately does not opt in. To opt in later, add
`orientation_preparation` to `env.vid2player.reward_weights` or to
`return_curriculum.weights_schedule`. Its presence separates the two terms:

- `orientation` weights **impact only**.
- `orientation_preparation` weights **preparation only**.
- Each retains its existing raw half-budget and signed scoring.
- Without the new component, `orientation` retains the historical combined
  reward (or impact only when `reward_mode: impact_only`).

For example, these are partial configuration sections to merge into a future
config, not a replacement for the existing net/target weights:

```yaml
reward_weights:
  orientation: 0.2
  orientation_preparation: 0.02
return_curriculum:
  orientation:
    reward_mode: preparation_and_impact
  weights_schedule:
    orientation_preparation:
      start: 0.02
      end: 0.01
      start_frame: 262144000  # Epoch 2000 at 2048 environments x 64 steps.
      end_frame: 275251200   # Epoch 2100.
```

`reward_mode: impact_only` still disables preparation, even when its weight is
present. Independent weights do not change preparation into progress-based
shaping or prevent positive preparation credit on misses.

TensorBoard exposes independent `reward/orientation` and
`reward/orientation_preparation` contributions, plus schedule weights when
scheduled. Existing `return/orientation_per_shot` remains the unweighted sum
of preparation and impact; its two existing submetrics remain separate.
Evaluation exports pick up both named reward components automatically.
