# Ground and court correction

Both scripts use `convert_amass_isaac_correct_ground.py` for input validation,
camera reconstruction, body alignment, SMPL reconstruction, and Z correction.
Importing the module does not load simulation dependencies or run conversion.

## Inputs and commands

Run from `vid2player3d` in the project's Python environment. Supply **one GVHMR
clip output folder** and its matching TennisProject CSV:

```bash
python uhc/utils/convert_amass_isaac_correct_ground.py \
  --gvhmr_dir ../GVHMR/outputs/demo_2/Arthur_Rinderknech_vs._Carlos_Alcaraz_reencoded-scene007-000 \
  --csv ../TennisProject/res_2/Arthur_Rinderknech_vs._Carlos_Alcaraz_reencoded-scene007-000.csv \
  --out_dir data/motion_lib/court_example --no_show

python uhc/utils/plot_ground_contacts_simple.py \
  --gvhmr_dir ../GVHMR/outputs/demo_2/Arthur_Rinderknech_vs._Carlos_Alcaraz_reencoded-scene007-000 \
  --csv ../TennisProject/res_2/Arthur_Rinderknech_vs._Carlos_Alcaraz_reencoded-scene007-000.csv \
  --out_dir /tmp/court_plots --no_show
```

`--tennisproject_data` is an alias for `--csv`. The folder must contain exactly
one `*_amass.pkl`, `0_input_video.json`, `0_input_video.mp4`,
`preprocess/vitpose.pt`, and `hmr4d_results.pt`. Use the matching video artifacts;
lengths, source identity, FPS, poses, translations, and body shape are checked.
The loader reads these local pickle/PyTorch artifacts as trusted project data.

The converter's `--num_motion_libs` defaults to 1 and controls output groups,
not frame sampling. Each folder currently represents one sequence; empty groups
are skipped. `--num_seq` limits sequences and the plotter also supports
`--sequence_name` substring matching. `--disable_xy_correction` runs the vertical
Z correction in the original GVHMR coordinate frame. Contact IK still runs
unless `--disable-ik-correction` is also specified.

The previous `--amass_data`, `--tp_*`, and `--trim_frames` options are removed.
All GVHMR-selected frames are retained. `--no_show` saves without opening windows.

### Corrected court video over SSH

Add `--verbose` to the converter to save two videos in `--out_dir`:
`<sequence>_corrected_court.mp4` and `<sequence>_ik_comparison.mp4`.
This also suppresses plot windows, so no display or GUI is needed:

```bash
python uhc/utils/convert_amass_isaac_correct_ground.py \
  --gvhmr_dir ../GVHMR/outputs/demo_2/Adrian_Mannarino_vs._Jiri_Lehecka_reencoded-scene000-002 \
  --csv ../TennisProject/res_2/Adrian_Mannarino_vs._Jiri_Lehecka_reencoded-scene000-002.csv \
  --out_dir data/motion_lib/court_video_example --verbose
```

Both H.264 videos retain every frame and the input FPS:

- **`_corrected_court.mp4` (960x540):** final result in orange, with original
  GVHMR motion as a translucent blue ghost (45% opacity) in the same scene.
  The original uses the plots' single first-frame yaw/XY registration, retaining
  its original relative movement and Z. The elevated rear camera remains fixed,
  framing both motions, the full court and net. Body/court depth occlusion is
  preserved. A compact legend identifies the final body and original ghost.
- **`_ik_comparison.mp4` (1920x540):** two 960x540 panels show **pre IK** in
  blue on the left and **post IK** in orange on the right. Both have the same
  corrected court root trajectory. Identical close-up cameras follow their
  combined mesh bounds with a smoothed target and constant zoom/heading. The
  bodies are fitted below the header with margins; no mesh offsets are applied.

One small, combined top-left overlay on the side-by-side video reports frame/source frame, IK on/off,
predicted left/right support mode, ankle/toe probabilities, blend weight,
maximum ankle/toe displacement from pre IK (cm), selected anchor residual (cm),
and selected joint horizontal speed before/after IK (cm/s). `LIMITED` means
reach or rotation-change limits prevented the full solve. Frame-zero speeds
and swing-frame anchor errors are `n/a`. The root translation and orientation
are fixed. Contacts are predictions, not measured forces.

Both views use court lines and a simple net matching the existing tennis viewer.
The final mesh is exactly the one saved in `*_render.pkl`: no additional
grounding, recentering, or heading changes are applied. The pre-IK panel uses
the mesh immediately before contact correction. Feet below the court surface
can be hidden. Camera settings, comparison colors, and video details are saved
under the sequence's `debug_video` (full court) and `debug_video_ik` (close-up)
entries in `args.yml`. For the moving camera, stored eye/target coordinates
describe its initial frame.

Rasterization and shading require CUDA and the existing PyTorch3D installation
in `vid2player3d`. There is **no CPU rendering fallback**. H.264 encoding runs
through FFmpeg on the CPU after GPU rendering. An early CUDA kernel check fails
explicitly if the process cannot access the GPU (including a sandbox that hides
it). No environment switch or dependency changes are required. Court rendering
requires XY correction, so `--verbose` and `--disable_xy_correction` cannot be
combined. Without `--verbose`, conversion does not import or run the renderer.

## Coordinates and frame matching

The downstream `embodied_pose/run.py` creates `HumanoidSMPLIM` or its visualizer.
`HumanoidSMPL` sets Z-up and an upward ground normal; `MotionLib` passes stored
root XY and rotations through. Tennis visualization uses a net at `(0, 0)`,
width 10.97 m, and baselines at Y=+/-11.89 m. The controller places the near player
at negative Y. Conversion therefore uses a right-handed, meter coordinate system:

- X: reference-court right.
- Y: toward the reference court's far baseline (near side is negative).
- Z: upward; ground Z=0.
- Quaternion order: XYZW, as required by PoseLib/Isaac Gym.

CSV `global_frame = JSON source.start_frame + motion_frame`. The JSON end frame
is exclusive. No guessed offsets, neighboring-frame averaging, or additional
trimming are used. CSV `res_2/0-<name>.mp4` names are normalized before matching.
Missing/duplicate rows and unusable calibration produce an explicit error.

ViTPose contains full input-video pixel coordinates and COCO17 joints. Indices
11 and 12 are left/right hips; their 2D midpoint approximates the pelvis image
location. There is no pelvis joint. The image coordinates and saved intrinsics
are scaled to TennisProject's **640x360** homography input coordinates. CSV
`court_kps` use the original drawing resolution and are scaled as well, then
checked against the homography to catch mismatched artifacts/resolutions.

TennisProject's reference net endpoints are `(286,1748)` and `(1379,1748)`, so the
center is `(832.5,1748)`. Reference pixel coordinates map to court meters with
`[10.97/1093, -23.78/2374]`. These and the quality thresholds are file-level
constants. The court length follows the downstream +/-11.89 m baseline drawing.

## Camera-aware hip reconstruction and heading

1. Refine each frame's focal length from the metric court homography, retaining
   the principal point and fx/fy ratio from the scaled `K_fullimg`. Fit the
   court-to-camera rotation/translation with OpenCV `solvePnP`. CSV court keypoints
   independently check the resolution convention. Both extrinsics and hip rays
   use the resulting court-calibrated intrinsics.
2. Infer GVHMR-world to court rotation from the camera extrinsics and the saved
   camera-space/global SMPL root orientations. Apply its closest yaw rotation
   to the body root orientation; preserve its gravity alignment and joint poses.
3. Estimate contact-supported vertical drift on the **original mesh and trajectory**, before
   changing XY or yaw. Reconstruct the hip-midpoint height and its pose-dependent
   offset from the pelvis root using the SMPL joints.
4. Intersect the hip image ray with the plane at that reconstructed hip height.
   Subtract the rotated hip-to-root offset to obtain the root's court XY.
5. Rebuild the mesh and skeleton using the corrected root position and orientation.
6. Apply contact-anchor leg IK, preserving that root translation and orientation.

A ground homography applied directly to hips would incorrectly treat their
height as zero. Here, reconstructed hip height is used even during crouches or
jumps; the midpoint is still an anatomical/keypoint approximation.

`K_fullimg` is an **input supplied to GVHMR**, not a recovered camera calibration.
By default, `estimate_K` in `GVHMR/hmr4d/utils/geo/hmr_cam.py` assumes
`fx=fy=sqrt(width**2+height**2)` and a centered principal point. Alternatively, a
configured `f_mm` supplies another focal assumption. Using that fixed K for the
court caused valid clips to fail the reprojection threshold.

The correction now fits a positive common multiplier on fx/fy against the court's
subpixel correspondences, using physical PnP fits and a bracketed scalar search
over 0.1–10 times the supplied focal length. Bounds that cannot bracket a physical
solution fail explicitly. A frontoparallel plane cannot identify focal length;
such frames retain the prior, report `focal_observable=False`, and still undergo
the same validation. Principal point, fx/fy ratio, and zero distortion remain
assumptions. There is no focal or XY temporal smoothing.

Fits require a camera above the court, positive
point depths, and at most 8 pixels RMS reprojection error at 640x360. This checks
consistency, not ground-truth accuracy. The threshold is unchanged. Saved
ViTPose may already contain interpolated low-confidence joints (validity=1 is
not model confidence), and upstream tracking/court inference has its own filters.

The SMPL model translation and skeleton pelvis translation are different:

```python
root_trans = trans + skeleton_tree.local_translation[0]
corrected_trans = corrected_root_trans - skeleton_tree.local_translation[0]
```

The skeleton uses `corrected_root_trans`; the mesh uses `corrected_trans`.
Heading alignment rotates about SMPL's true pelvis, accounting for the tiny
rounding difference in the XML skeleton's pelvis offset.

## Geometry-supported vertical drift (v2)

`ground_drift.py` replaces the windowed RANSAC correction. The old final equation
subtracted the current mesh minimum, canceling jump clearance even with a perfect
ground model. The replacement subtracts a time-varying error from the original
root trajectory; it does not smooth the root's actual motion.

Foot regions contain vertices with more than 0.5 total skinning weight on that
side's ankle/toe joints. Their lowest surface points supply sole heights.
GVHMR predicts joint stationarity, not shoe/floor contact. In v1, requiring a
high stationarity score left multi-second observation gaps during ordinary
footwork; the fitted bias could not remove floating inside those gaps.

V2 separates vertical support from horizontal foot locking:

- Strict stationary support retains GVHMR hysteresis (enter 0.8, exit 0.5),
  ankle/toe horizontal speed at most 0.75 m/s, relative sole height within
  0.08 m of the lower foot, and at least three frames. Only these intervals
  can lock a foot horizontally through IK.
- Additional vertical support accepts a slow ankle OR toe near the lower sole
  for at least two frames, even with very low GVHMR scores. This accommodates
  slow sliding, rolling, and brief support. It does not recognize arbitrary
  fast slides. There is no absolute-height gate before grounding.
- Candidate flight needs both soles to rise above their endpoint baseline,
  a coincident pelvis excursion, and sustained downward pelvis acceleration.
  Both soles are compared against the same estimated floor; a foot already
  raised before takeoff can descend during a genuine jump. Sole peaks need
  at least 2.5 cm prominence; acceleration must exceed 2.5 m/s²
  downward over at least half the excursion core. Candidate durations are
  0.10–1.30 s. Strong contacts can bracket a whole excursion; otherwise the
  acceleration interval plus a 0.10 s transition margin bounds it. Strong
  stationary contacts win at takeoff/landing boundaries. Short raised clip
  ends also require pelvis displacement and acceleration evidence.

Motion signals are smoothed over 0.045 s for flight inference only; linear
extrapolation prevents artificial acceleration at clip boundaries. The root
trajectory itself is not smoothed. These are kinematic hypotheses, not measured
contacts or independently verified jumps. A reconstructed height bump can still
mimic flight, and small or unusual jumps can be missed. No image-based contact
classifier or independent height measurement is used. Geometry-recovered
supports explicitly set `requires_review` for source-video validation.

One bias knot is fitted at each inferred vertical support frame. Weighted Huber
residuals (0.02 m scale) target the **lowest sole minus 0.002 m**, rather than
trying to ground a higher stationary foot while another reconstructed foot
already sits lower. A squared second-difference penalty, scaled by FPS with a
0.10 s smoothing parameter, permits increasing or decreasing drift. At support
knots, lowest-sole clearance must remain within 0.012 m of the 0.002 m target.
This upper-clearance constraint prevents smoothing from leaving support frames
hovering. A lower non-foot surface can make that target incompatible with the
floor constraint; such frames are reported as `support_floor_conflict_frames`.

Flight frames provide no grounding observations. Linear interpolation fills
gaps, and unsupported clip ends hold the nearest knot. Frames with neither
support nor flight evidence remain unsupported, not confirmed airborne.
Clips with no support evidence fail explicitly, including with IK off.

At support knots, the bias cannot lower the mesh below 0.002 m. If the interpolated
bias would cause penetration inside an unsupported gap, a separate upward-only
safety lift clears the mesh. This lift does not warp neighboring support estimates;
it can alter flight shape where the baseline and input geometry are incompatible.
Diagnostics distinguish `baseline_drift_m`, `safety_lift_m`, and effective `drift_m`.
Ordinary airborne heights provide no fit observations or downward constraints.

Long unsupported spans, large residual support heights, sparse evidence, and
large safety lifts set `requires_review` and explanatory `review_reasons` in the
ground summary. Clearing the floor does not establish true contacts or accurate
jump heights, and sparse evidence can leave floating unresolved.

New exports use an explicit floor reference of Z=0 and store `min_verts_h=0`.
Thus `MotionLib.get_motion_state(adjust_height=True)` does not subtract the mean
airborne height. An explicitly configured `ground_tolerance` still adds its usual
constant offset. Older motion libraries retain their previous behavior.

The current batch script writes `data/motion_lib_3` and runs headlessly. It
skips only clips with both serialized artifacts and `.ground_v2_complete`;
the converter writes that marker after all requested outputs are saved and
removes it at the beginning of a rerun. A v1 marker cannot skip v2 conversion.
The script exits nonzero if a clip fails. It does not automatically reject
`requires_review` clips. Use direct single-clip converter commands and separate
output directories for small A/B trials; development artifacts are under the
repository's `tmp/ground_v2_2026-11-12/`, not the existing motion libraries.

## Contact-anchor IK and A/B comparison

IK is enabled by default in both conversion and the plotting helper. Add
`--disable-ik-correction` (also accepts `--disable_ik_correction`) for the
pre-IK baseline. Use separate output directories for the two runs:

```bash
# Run one clip from vid2player3d, in the existing environment.
clip=Adrian_Mannarino_vs._Jiri_Lehecka_reencoded-scene000-002
python uhc/utils/convert_amass_isaac_correct_ground.py \
  --gvhmr_dir "../GVHMR/outputs/demo_2/$clip" \
  --csv "../TennisProject/res_2/$clip.csv" \
  --out_dir "../tmp/ground_ik/$clip" --no_show
# Repeat with --disable-ik-correction and a different --out_dir for pre-IK.
```

The converter reads `net_outputs/static_conf_logits` from `hmr4d_results.pt`.
Missing predictions fail explicitly because drift fitting also needs them. With IK disabled,
predictions still produce contact diagnostics, but poses stay
unchanged. The two video panels then match and the overlay says `IK OFF`.

`contact_ik.py` uses separate ankle/toe stationary probabilities with hysteresis
(enter 0.8, exit 0.5), pre-IK skinned-foot minimum height between -0.10 and 0.08 m,
and at least three consecutive frames per support mode. Foot vertices are
selected from the actual SMPL skinning weights. Modes are swing, ankle, toe,
and flat support. Anchors are fixed at the first frame of each accepted mode
interval. Their Z is adjusted using the joint-to-sole offset so the contacting
surface reaches 0.002 m; ankle joint centers are never set to floor height.
IK is restricted to `stationary_support_mask`; geometry-recovered vertical
supports do not become horizontal foot locks.
Flat support fixes ankle position and foot orientation. Toe support fixes the
toe while allowing input foot rotation around it; ankle support fixes only
the ankle. Three-frame smoothstep ramps reduce corrections near transitions.

Analytic two-bone IK changes only hip, knee and ankle rotations. It retains
the input knee bending side, constrains flexion to 5–155 degrees in the full
geometric solve, and caps each local rotation correction at 60 degrees.
Blending and correction caps can leave anchor error: these are conservative
safeguards, not a guarantee of biomechanical feasibility. Unreachable anchors
are reported rather than moving the root or stretching bones. A final skinned-mesh
guard reduces unsafe pose edits toward the pre-IK pose, restoring that feasible
pose exactly if necessary. Such frames are marked `mesh_limited`; final anchor
residuals and speeds are recomputed after this guard. No extra steps are synthesized.
Final velocities are rebuilt from the corrected poses.

The original-vs-court trajectory plots are retained. `args.yml` includes IK
settings and summary statistics. Per-frame
arrays are under `correction_diagnostics.pkl['sequences'][sequence_name]['ik']`:
support modes (0 swing, 1 ankle, 2 toe, 3 flat), probabilities, blend weights,
anchors, residuals, limit flags, before/after ankle/toe positions, displacements,
and horizontal speeds. Feet are ordered left/right, then ankle/toe. Speed
summaries use adjacent frames in the same non-swing support mode, including
blend frames. All persisted distances/speeds are meters and meters/second;
the video and IK image panels convert them to centimeters.

## Outputs and diagnostics

The converter writes `mlib_part_*.pth`, matching `*_render.pkl`, shape/split
metadata, `args.yml`, and `ground_correction_<sequence>.png`. That image now
includes a compact root XY trajectory on the player's half-court, X/Y versus
time, and the Z diagnostics (before IK). IK panels show per-foot 3D displacement
from pre IK (the larger of ankle/toe displacement, matching video `move`),
remaining 3D anchor error, selected contact modes, and pre/post horizontal
speed for adjacent frames in the same contact mode. Gaps in the speed curves
mean swing or a mode transition, not zero speed. Crosses on the residual plot
mark solver-limited frames. A summary gives mean/maximum foot displacement,
contact/limited frame counts, and the unchanged root. The displacement mean
includes all frames, including swing. Contact modes are model predictions,
not measured ground contact. Z plots mark predicted support observations.
The plotting script saves `trajectory_and_ground_contacts_<sequence>.png` with
XY, X/Y over time, corrected 3D motion, and original/corrected foot heights.

For meaningful trajectory comparisons, the **original** GVHMR path is registered
using a single first-frame yaw and XY offset to the corrected path. Its relative
motion is unchanged. Labels distinguish this reference from the corrected path;
the per-frame correction is never used to warp the reference trajectory.

Both scripts keep `args.yml` short: input paths, source start/end frames,
coordinate conventions, constants, calibration error summaries, comparison
registration, and optional video settings. `source.end_frame` is exclusive;
every frame is retained, so no explicit frame-index array is saved.

Per-frame arrays go in `correction_diagnostics.pkl` next to `args.yml`, which
references it through `diagnostics_file`. Its `camera` dictionary contains
intrinsics/extrinsics, reprojection errors, yaw corrections, and discarded tilt.
`intrinsics_640x360` contains the court-calibrated matrices used for reconstruction;
`gvhmr_intrinsics_640x360` preserves the original supplied matrices. Per-frame
`focal_scale_from_gvhmr`, `focal_observable`, and
`gvhmr_prior_reprojection_rms_640x360_px` expose calibration changes and degeneracy.
Its `sequences[sequence_name]` dictionary contains `reconstructed_hip_midpoint_m`,
`original_root_m`, and `corrected_root_m`. Positions are meters; original roots
use the GVHMR frame and corrected roots use the court frame. Row `i` corresponds
to `source.start_frame + i`. Load with `joblib.load(path)` to get NumPy arrays.
With XY correction disabled, camera/root correction arrays are absent; IK
diagnostics are still saved when stationary predictions are available. Use
distinct output directories to keep separate runs' metadata.

The sequence's `ground` dictionary contains the per-frame baseline/effective
drift, safety lifts, vertical `support_mask`, strict `stationary_support_mask`,
`geometry_support_mask`, support confidence, before/after sole heights,
horizontal joint speeds, pelvis acceleration, knot indices, and active floor
constraints. `flight_mask` and `flight_intervals` (start, end exclusive) describe
the final flight hypothesis. `flight_candidates` stores candidate start/end/peak
triples before strong stationary contacts are restored. Support-height summaries
measure the lowest sole, not both feet individually. Short summaries and
settings remain under `sequences[sequence_name]['ground']` in `args.yml`.

## Shared API and verification

- `load_correction_inputs(folder, csv)` validates artifacts and prepares cameras.
- `smpl_robot_context()` owns and cleans up temporary geometry.
- `correct_smpl_sequence(entry, robot, xy_context=...)` runs the shared pipeline.
- `build_motion_output(...)` serializes every frame with consistent poses/positions.
- `draw_xy_comparison(...)` supplies the shared XY plotting logic.

```bash
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python -c \
  'from isaacgym import gymapi; import unittest; unittest.main(module=None, argv=["unittest", "discover", "-s", "uhc/utils/tests", "-v"])'
```

Tests cover synthetic elevated-hip camera geometry, body heading, mesh/skeleton
alignment, jump/crouch preservation under drift, unsupported boundaries, floor
constraints, grounded export references, frame matching/resolution, stale inputs,
full frame retention, import safety, and plot output. V2 additionally checks
low-score sliding support without horizontal locks, ballistic jumps with slow
horizontal feet at 30/60 FPS, jumps with a previously raised swing foot,
unilateral foot lifts, pelvis bobs, fast-growing drift at clip boundaries,
and bounded support clearance. Isaac Gym initializes first
because the retargeting tests also use MotionLib. Existing motion libraries must
be regenerated to include court correction.
