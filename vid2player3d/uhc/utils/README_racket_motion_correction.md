# Selective offline racket correction

Run from `vid2player3d` in the project's conda environment:

```bash
PYTHONPATH=..:. python uhc/utils/correct_racket_motion.py \
  --video data/motion_lib_4/CLIP --out-dir ../tmp/racket_correction \
  --cfg fixed_semi_western --device cpu
```

The input is one grounded, court-aligned, cleaned MotionLib folder. The output
is `OUT_DIR/CLIP`, with the same MotionLib class, frame count, FPS, skeleton,
body metadata, sequence identity and anatomical handedness. Inputs are never
overwritten. Existing output destinations are rejected. Only the MotionLib and
`args.yml`, `shape_data.pkl`, and `seq_name_splits.pkl` companions are copied.
Embedded handedness takes precedence over sidecars, including embedded unknown.
Unknown clips retain their motion; `--unknown-hand left|right` explicitly assigns
an unknown clip without overriding known handedness.

## Correction

Wrist repair is independent of alignment. Local rotation-vector components are
clipped to the selected XML asset's wrist limits. Added corrections are smoothed
with an 80 ms Gaussian and projected into limits again. Valid motion outside the
smoothing neighborhood remains unchanged. Left and right limits are distinct;
these are fixed-grip simulator limits, not a claim of anatomical ground truth.
Large repairs can move the racket head beyond the alignment budget.

Net alignment is selective augmentation. The existing wrist-velocity detector
supplies approximate timing and confidence. Only groundstroke-like events with
confidence at least 0.6 qualify. Overheads and ambiguous events get wrist repair
only. There is no target percentage of corrected shots.

For each qualifying event, test constant forearm rolls in 5 degree increments,
smallest first, up to 45 degrees either way. Roll is about the actual forearm
bone axis, preserving shoulder rotation, elbow bend and wrist position exactly.
A cosine taper enters/exits the correction over 200 ms. To accommodate
approximate timing, try the detected peak and up to three frames either side.
The chosen roll must bring that target frame within 25 degrees of the net on
a consistent face branch. Already aligned centers are left alone. The complete tapered interval
must pass joint limits, a 10 cm racket-head displacement budget relative to the
original motion, added-roll speed/acceleration checks, and sampled racket ground,
torso, head and support-hand checks. Nearby support-hand handle displacement
is limited to 1 cm. Collision clearance may not worsen relative to the repaired
baseline beyond 1 mm. Overlapping accepted intervals are skipped.

If no candidate passes, retain wrist repair without adding alignment. No shoulder
IK, nonlinear optimizer, Jacobian, or spline-window stitching is used. Candidates
run on CPU with NumPy/SciPy; `--device` still selects the device for optional SMPL
validation/rendering. Sampling does not guarantee full mesh collision freedom;
kinematic confidence does not prove ball contact or shot type.

## Inspection

Outputs include `report.json`, `diagnostics.npz`, and `metrics.png`. Reports give
wrist and arm violations separately, groundstroke frames within target before
and after, alignment decisions, changed-frame counts and correction timing.
Diagnostics include forearm roll, selected intervals, face angles, wrist
violations and total wrist/head displacement. Report schema version is 2;
solver-window diagnostics have been removed.

`--verbose` additionally renders the existing original/corrected comparison
video at native FPS. Routine batch processing omits it. Output serialization,
FK, edited velocities, fractional MotionLib interpolation and any available
source skin-floor cache are still validated before publishing. A publication
failure retains diagnostics in a separate `.failed` folder.

`--audit-only` writes diagnostics without correcting/exporting motion.
`--replot EXISTING_OUTPUT --out-dir DESTINATION` regenerates metrics without
loading MotionLib or the simulator.

Custom YAML accepts `settings` and optional `assets: {left: ..., right: ...}`.
Paths are relative to the YAML. Settings are defined in `CorrectionSettings`;
old optimizer-specific settings are no longer accepted. For example:

```yaml
settings:
  forearm_correction_deg: 45
  head_displacement_m: 0.10
  target_angle_deg: 25
  event_confidence: 0.6
  smoothing_s: 0.08
```

This tool changes reference motions only. Use the corrected libraries through
the existing imitation/export/conversion pipeline to reach decoder training;
no decoder, loss, or training configuration is changed here.
