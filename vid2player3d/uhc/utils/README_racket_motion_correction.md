# Offline racket-aware arm correction

`correct_racket_motion.py` processes **one video folder** containing a cleaned,
grounded MotionLib (such as `data/motion_lib_4/CLIP`). Output is another MotionLib
folder with the same sequence, number of frames, tensor shapes/dtypes, body
shape, sampling rate, and joint order. It is not a decoder dataset or rollout
export converter. It does not train a model or run a simulator.

Run from `vid2player3d` in the `vid2player3d` conda environment:

```bash
PYTHONPATH=..:. python uhc/utils/correct_racket_motion.py \
  --video data/motion_lib_4/CLIP \
  --out-dir ../tmp/racket_motion_correction/my_run \
  --cfg fixed_semi_western --device cpu
```

The destination is `OUT_DIR/CLIP`; there is no handedness subdirectory.
Handedness is recorded in `report.json` and embedded in MotionLib for low-level
consumers. The destination must not already exist. Inputs are never overwritten.
One source folder must contain exactly one `mlib_part_*.pth` and one sequence;
multi-video libraries and non-cleaned MotionLib pose caches are rejected.
Only trusted project pickle files should be loaded.

## Inputs and handedness

Only the MotionLib, its `args.yml`, an existing handedness annotation, and the
selected racket profile are needed. No original video, GVHMR output, TP CSV,
segmentation checkpoint, or camera calibration is opened. `args.yml` must
confirm meters, Z-up, and court alignment, and match the motion's sequence/FPS.
The native skeleton is recovered from stored transforms and validated against
all frames. There is no body-shape retargeting.

Handedness follows the existing loader. An "embedded record" means the
`_motion_handedness` list stored inside the `.pth` MotionLib object, one record
per sequence. If that list exists, its records are used and the folder's
`handedness/handedness.json` or `handedness.json` is not consulted. For example,
embedded `right` plus a JSON saying `left` resolves to `right`. An embedded
`unknown` also stays unknown even if a sidecar says `left`. Only when the
embedded list is absent does the loader look up the exact sequence in a sidecar.
This is the same rule used by retargeting and the low-level loader; it preserves
an earlier explicit override rather than silently replacing it.

The resolved compact record is always embedded in the output, so training does
not need the original handedness folder. Unknown clips retain their original
motion tensors; their `.pth` bytes are preserved when the resolved record is
already embedded and unchanged. Otherwise the library is reserialized to add
that record without changing the motion. To explicitly assign an unknown clip:

```bash
PYTHONPATH=..:. python uhc/utils/correct_racket_motion.py \
  --video data/motion_lib_4/CLIP --out-dir ../tmp/racket_motion_correction/override \
  --unknown-hand left
```

This flag never changes an already known hand. Original annotation provenance
is retained in `report.json`; the output's embedded annotation records the
explicit override. No motions are mirrored or merged.

## What changes

The solver can edit the selected anatomical shoulder, elbow, and wrist. Root,
legs, torso, collar, the other arm, and distal hand **local** rotations stay
unchanged. Descendant global transforms and edited joint velocities are updated.
Their tensor shapes, dtypes, and the existing MotionLib class are preserved.
Only the corrected `mlib_part_*.pth` and existing `args.yml`, `shape_data.pkl`,
and `seq_name_splits.pkl` companions are exported, alongside this tool's own
diagnostics. There is no recursive folder copy: source videos, images, render
caches, ground diagnostics, handedness JSON/plots, and other files are omitted.
`args.yml` retains the coordinate/sequence contract for later validation and
repeat correction. Handedness is stored inside MotionLib, with original
annotation provenance also recorded in this tool's `report.json`.

If a source render cache exists, SMPL skin deltas are checked against its
original floor clearance. The cache is not exported or required by the video
renderer.

The fixed semi-western preset reads actual attachment geometry and arm limits
from the Djokovic/right or Nadal/left XML asset **by anatomical name**. The
left wrist limits are read independently, not copied from the right. The XML
files are not modified. The same virtual attachment is used on the input's
native skeleton. If you subsequently retarget body geometry, revalidate or
apply correction on that resulting geometry.

## How the correction is solved

The racket is rigidly attached to the wrist using the fixed grip's XML geometry.
It has no independent rotation variable. **The solver optimizes arm rotations
jointly, and forward kinematics determines the resulting racket orientation.**
It does not first rotate a free racket to a target and then attempt to IK an arm
onto it. A displacement budget is a safety limit, not an orientation target.

For each clip the procedure is:

1. Recover the native skeleton's rest offsets from the stored local/global
   transforms. Verify that forward kinematics reconstructs the input throughout
   the clip. Read the anatomical arm's limits and rigid racket attachment from
   the selected asset. The input motion is the reference for pose and path
   preservation; body shape is never fitted again.
2. Infer likely attack timing from pelvis-relative wrist motion, and detect a
   raised-wrist overhead hypothesis. This produces a smoothly tapered orientation
   weight and a broad preferred cone, rather than a ball-contact target. Nearby
   support-hand frames activate an additional handle relationship constraint.
3. Consider overlapping 18-frame windows with a 12-frame stride. Skip windows
   with neither attack weight nor existing arm-limit violations. Each active
   window optimizes three rotation-vector corrections for each of the shoulder,
   forearm/elbow, and wrist: nine values per spline knot, with knots every three
   frames and at the final frame. Cubic splines interpolate these corrections.
   Each local rotation is composed as `q_new = exp(delta) * q_source` on SO(3).
4. Evaluate forward kinematics for each candidate, deriving the elbow/wrist
   positions, racket head, face normal, and sampled collision geometry. The soft
   objective penalizes face error *outside* the preferred cone during attack
   windows, together with pose changes, wrist/head displacement, and correction
   speed/acceleration. Pose corrections are normalized by their per-joint
   budgets, so a large shoulder edit costs more than the same forearm edit.
   Once inside the cone, there is no reward for pointing exactly at the net.
5. Use SciPy SLSQP to adjust all these arm corrections together. PyTorch computes
   the objective, inequalities, and their derivatives. Hard constraints enforce
   asset joint limits, per-joint rotation budgets, wrist/head path budgets,
   elbow-opening change and bending-plane sign, support-hand coupling, sampled
   collision clearance, and added correction speed/acceleration. Constraints are
   checked at every original frame, not just spline knots, with two fixed
   neighbor frames on either side for seam rate/acceleration checks.
6. Keep the best feasible iterate seen in the window, provided it improves on a
   feasible initial solution. A solver termination flag alone cannot authorize
   a correction. If no feasible candidate exists, retain the previous solution
   or source pose. After combining windows, recheck connected edited intervals
   against the final sequence and revert any unsafe interval. Serialize updated
   local/global transforms and joint velocities, then reload with the actual
   MotionLib consumer and verify interpolation, format, and protected values.

This constrained IK therefore trades orientation improvement against preserving
the recorded motion. For example, if twisting the wrist towards the net would
move the head too far, it can coordinate a small shoulder and forearm change;
if the whole arm cannot achieve it within the constraints, the orientation may
remain outside the preferred cone. Walking has no net-facing objective, although
existing joint-limit violations can still be repaired.

Torso/head/ground collision checks use sampled racket geometry and moving arm
points; existing source penetration may not grow by more than the configured
tolerance. These proxies are not full mesh self-collision certification. When a
source render cache exists, the separate skin check rejects more than 1 mm of
additional floor penetration. No finger grip reconstruction is attempted.

Fast forward wrist travel proposes groundstroke attack windows. Raised-wrist
events use a shared overhead mode for serves and smashes; no toss is required.
There is no net-facing objective during walking, loading, or outside the attack
envelope. Timing is kinematic, not a measured ball contact. The two-sided
string-bed face error is `acos(abs(dot(normal, court_net_direction)))`, not the
shaft angle. Preferred attack cones are 45 degrees for groundstrokes and 60 for
overheads. Close-wrist intervals additionally preserve the supporting hand's
relationship to the handle; no finger grip reconstruction is attempted.

The default path budgets are 2 cm at the wrist, 3 cm at the head during the
strongest attack frames, and 5 cm otherwise. Pose budgets are 15 degrees at the
shoulder, 90 at the forearm, 45 at the wrist, and 10 degrees of elbow-opening
change, always subject to actual asset limits. Correction rates are limited to
600 degrees/s and 6,000 degrees/s²; these constrain added correction, not the
original serve velocity.

Infeasible windows retain the previous feasible solution or original motion.
The final stitched sequence is checked again; unsafe connected edited intervals
are reverted. Thus untouched source violations may remain. Read coverage and
residual violations together with angle improvement. A feasible solver iterate
may be accepted even if SLSQP reaches its iteration limit; `solver_success`,
constraint residual, and termination message are recorded separately.

## Diagnostics and repeatable inspection

Every successful invocation writes:

- `metrics.png`: four uncluttered panels for face angle, maximum arm-limit
  violation, per-joint correction magnitude, and wrist/head path displacement.
  Green bands indicate preferred cones during kinematic attack hypotheses.
- `diagnostics.npz`: final corrections, each window's selected candidate and
  boundary context (including rejected candidates), attack weights/cones,
  support-hand flags, and plot data. Window/frame mappings are in the report.
- `report.json`: fingerprints, configuration, original/effective handedness,
  solver status/residuals, intervals, coverage, and limitations.

`--audit-only` writes diagnostics without solving or copying motion files.
Unknown clips have an explicit skipped/unchanged plot rather than an assumed
right-handed angle calculation.

Add `--verbose` to the normal command to also write `comparison.mp4`: a low-quality
960×600 mesh video at the motion's native FPS with an overview and three inset
views of the player from the front, right, and left. Corrected motion/racket is orange; original
motion/racket is a translucent blue ghost. The original arm also has a faint
blue trace so it remains visible through the corrected mesh. Both poses have
their per-frame root translation removed; the root stays at the origin. Root
orientation is retained to preserve the original turns. The overview camera
stays fixed. Front/right/left are views of the **player**, defined by the initial
anatomical shoulders. All three inset cameras are fixed for the entire clip:
position, height, orientation, and zoom do not follow the wrist or racket. They
fit the original and corrected player poses and the full racket sweep once, with a shared fixed
vertical center. The root stays at the same screen position within each view.
The height of the orthographic inset cameras relative to the anchored root is
recorded in `report.json` under `video.inset_camera_height_root_m`. The player
can turn naturally relative to these initial view directions. This affects
visualization only, never output motion. Every source frame is rendered at real playback speed; the report lists
source frame indices and FPS. This preserves fast wrist/racket changes that the
previous 10 FPS preview could miss, at the cost of more preview rendering time.
For an unknown hand, the unchanged player is shown without an assumed racket
attachment. With `--audit-only --verbose`, both overlays show
the uncorrected reference.

SMPL skinning, OpenCV rasterization, and video encoding for this preview are
only invoked with `--verbose`. The default path does not import the video module
or generate preview meshes. The preview uses source body shape/scale and fresh
meshes; a source render cache is not needed.

If preview rendering/encoding or output validation fails, no MotionLib is
published. A separate `CLIP.failed` diagnostics folder retains the expensive solver results and the
error; repeated failures receive distinct suffixes.

Regenerate the figure without loading MotionLib, SMPL, Gym, or running IK:

```bash
python uhc/utils/correct_racket_motion.py \
  --replot ../tmp/racket_motion_correction/my_run/CLIP \
  --out-dir ../tmp/racket_motion_correction/replot
```

For custom budgets, pass `--cfg path/to/settings.yml`:

```yaml
settings:
  wrist_displacement_m: 0.02
  contact_head_displacement_m: 0.03
  head_displacement_m: 0.05
  max_iterations: 100
# Optional fixed-grip XMLs; paths are relative to this YAML.
# assets:
#   right: /path/to/right_asset.xml
#   left: /path/to/left_asset.xml
```

Configuration fields are defined by `CorrectionSettings` in the solver module.
The optimization is float64 on CPU by default; `--device cuda:0` moves geometry
and derivatives to CUDA when available, while SLSQP remains CPU-based. Actual
MotionLib serialization still needs the project's Isaac Gym environment, with
Gym imported before PyTorch. No environment is created.

## Why CPU correction can be slow

This is a nonlinear constrained optimization, not a single per-frame IK pass.
With the defaults, an 18-frame window has seven spline knots (63 optimization
variables) and hundreds of framewise inequalities. SLSQP may take up to 100
iterations per window, with additional candidate evaluations during line search.
Each derivative evaluation builds a dense constraint Jacobian by automatic
differentiation through arm kinematics, racket samples, collisions, and temporal
constraints. Adjacent windows overlap, so some frames are solved multiple times.
Clips with widespread joint-limit violations are solved even outside attack
windows. Infeasible or tightly constrained windows can consume many iterations
and ultimately retain the input, so unchanged output does not imply little work.

The previous validation examples took about 101 seconds for 437 frames and
258 seconds for 443 frames on the available CPU; these are observations rather
than a throughput guarantee. Geometry/Jacobian evaluation and SLSQP are the
expected main costs; model loading, optional source-cache skin validation,
serialization validation, and plotting add overhead. These stages have not been
individually profiled. `--verbose` adds skinning/rasterization/encoding for every source frame.
The report records total wall time, per-window iteration counts and termination
reasons, and, when enabled, preview wall time.

CUDA moves geometry and differentiation, but SLSQP's dense constrained solve
still runs on CPU and exchanges arrays with the device; small windows do not
guarantee a GPU speedup. Reducing `settings.max_iterations` can shorten runs but
may reduce repair coverage. Larger knot spacing reduces variables but also
flexibility. Neither change relaxes the final safety constraints. `--audit-only`
skips optimization; `--replot` uses cached results without another solve.

Tests:

```bash
PYTHONPATH=..:. python -m unittest \
  uhc.utils.tests.test_correct_racket_motion_io \
  uhc.utils.tests.test_racket_motion_correction -v
```

Use corrected references as low-level training targets, then evaluate actual
tracking before adopting them. This tool does not change training manifests,
losses, decoder/controller configurations, or checkpoints. Low-level exported
motion and runtime adapters are intentionally deferred.
