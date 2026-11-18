# Single-video handedness labeling

Run in the `gvhmr` environment, from the repository root:

```bash
conda run -n gvhmr python vid2player3d/uhc/utils/label_motion_handedness.py \
  --video vid2player3d/data/motion_lib_4/Amanda_Anisimova_vs._Iga_Swiatek_reencoded-scene027-000 \
  --tp_dir TennisProject/res_2 \
  --higher_res_dir TennisProject/chopped_2 \
  --gvhmr_dir GVHMR/outputs/demo_2 \
  --device cpu
```

Use `--device 0` for the first CUDA device, or `--device cuda:0`. The default
output folder is `<video>/handedness`; override it with `--out-dir`.
The motion library is read only, and is not copied or reserialized.
Only load trusted project motion libraries and model checkpoints (PyTorch pickle).

The frozen COCO `yolov8x-seg.pt` checkpoint is expected in
`GVHMR/inputs/checkpoints/yolo/`. Override with `--checkpoint`. Download it from
the [official Ultralytics release](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x-seg.pt).
Dependencies are NumPy, SciPy, PyYAML, PyTorch, OpenCV, Matplotlib and Ultralytics;
verbose video output also uses ImageIO and imageio-ffmpeg.
no Isaac Gym, SMPL model evaluation, SAM installation, training, or manual labels
are needed. A tensor-only MotionLib record reader avoids simulator imports.

## Inputs and alignment

`--video` is one grounded motion **folder**, with exactly one sequence in one
`mlib_part_*.pth` and the converter's `args.yml`. Joints must use the converter's
24-body MuJoCo order, meters, and Z-up coordinates.

GVHMR supplies only `0_input_video.json`, `preprocess/vitpose_raw.pt`, and
`preprocess/bbx.pt`. Its MP4 is never opened. The source range is end-exclusive.
`--tp_dir` supplies the matching CSV; `--higher_res_dir` supplies the original
`<clip>.mp4`, as in `GVHMR/extraction_pipeline.sh`. Only that original video is
decoded. Source `global_frame` indexes the high-resolution original; CSV
`local_frame` indexes the annotated TP render and is saved for provenance only.
Neither the annotated TP MP4 nor the GVHMR MP4 is opened. Pose pixels are
rescaled using correction metadata's `input_video_size`; an aspect-ratio change
is rejected because scaling cannot correct cropping. Frame-count, FPS, sequence
identity and contiguous CSV mapping are checked before inference.

Assume one continuously tracked player, without camera cuts. A serve is **not**
required. Ball coordinates are saved from the CSV as provenance but are not used
to decide handedness. They retain the CSV coordinate system, which need not be
the original video resolution. Court homographies are unnecessary for this version.

## Scoring

The script decides which **anatomical hand holds the racket**. Left and right
come from the player's joint labels, not their position on the screen.

### 1. Find possible shots using the corrected 3D motion

The corrected joints in `--video/mlib_part_*.pth` supply all 3D measurements.
The converter's `args.yml` must confirm court alignment (`xy_enabled: true`
and Y toward the far baseline). For the near player, positive Y points toward
the net. No screen-left/screen-right assumption determines anatomical hand labels.

The script smooths joint positions over roughly 0.04 seconds and uses three
complementary measurements:

- **Wrist minus pelvis, in fixed court axes:** subtracting the pelvis removes
  running but retains movement caused by shoulder/trunk rotation. The Y velocity
  distinguishes swinging toward the net from withdrawing an arm backward.
- **Wrist minus shoulder, rotating with the torso:** measures arm movement and
  travel separately from body rotation. Its speed alone cannot choose a hand.
- **Wrist height above the head, elbow angle, and shoulder-to-wrist reach:**
  describe overhead reach, arm extension, and recovery. An elbow angle near
  180 degrees means a straight arm.

Distances use pelvis-to-chest length (a torso length), except wrist separation
used for deciding one-arm movement, which uses shoulder width. Velocities are
in torso lengths per second.

Candidate peaks come from either shoulder-relative wrist speed (minimum 2,
prominence 1) or forward wrist velocity (minimum 6, prominence 3). Nearby peaks
less than 0.45 seconds apart are combined, retaining the stronger forward peak.
Each event extends up to 0.6 seconds before/after its peak; neighboring event
windows are split at their midpoint. **All scores are calculated after this
split**, so they describe the same frames used for voting.

For each arm, find its maximum forward velocity within 0.2 seconds of the event
peak. This is the arm's candidate attack frame, not a detected ball-contact
frame. The horizontal sweep uses 0.2 seconds before and up to 0.35 seconds
afterward. Arm opening is measured over a separate loading-to-extension phase:

- Search from at most 0.4 seconds before the attack to roughly 0.067 seconds
  afterward, staying inside the event. Find the largest elbow opening with the
  loading frame preceding the extension peak.
- Measure reach increase from that same loading frame to maximum reach during
  this opening phase. The elbow and reach can peak before maximum wrist speed.
- If the elbow has already folded more than 25 degrees from its extension peak
  by the attack frame, that earlier opening cannot establish extension evidence.
  A peak after the attack means the arm is still extending, not recovering.

This avoids requiring the arm to continue straightening at its fastest forward
instant. The short endpoint elbow change is still retained for checking a
horizontal sweep or recovery; it is saved as `elbow_change_at_attack`.

The stroke checks are:

1. Require forward velocity of at least 6. At that frame, the other wrist must
   move forward less than half as fast, wrist separation must be at least 1.2
   shoulder widths, and the average cosine between the two wrist velocities
   over roughly 0.13 seconds around that frame must be below 0.5. A cosine of 1 means the
   wrists move in the same direction; -1 means opposite directions. This avoids
   choosing the faster wrist in a two-handed stroke.
2. Require **either** elbow opening of at least 25 degrees and reach increase of
   at least 0.1 torso lengths, **or** a strong horizontal sweep (forward velocity
   at least 10, horizontal position span at least 1.5 torso lengths, and elbow
   change greater than -15 degrees), **or** an overhead hitting sequence below.
   A straight-arm swing can therefore qualify without large elbow extension.
3. An overhead sequence requires the attacking wrist at least 0.25 torso lengths
   above the head, a later descent of at least 0.7 torso lengths relative to the
   head, and elbow opening of at least 20 degrees. `serve_like` includes overhead
   smashes; it is not a definitive tennis stroke label.
4. If the opposite wrist was raised at least 0.4 torso lengths above the head
   0.1–0.9 seconds earlier and has since fallen by at least 0.5, boost the
   overhead score by 25%. This also supports a clip beginning with the toss arm
   already raised. **A toss is optional: its absence never disqualifies a smash.**

An arm passing these checks scores forward velocity ×
(1 + 0.5 × elbow opening / 60), with the opening factor capped between 0 and 1,
and the optional toss boost applied afterward. Rejected arms score zero. The
winner must outscore the other arm by at least 1.7 (other score floored at 0.25).
Shoulder-relative speeds of 35 or more reject an event as implausible.

Without confirmed court alignment the script retains its earlier, conservative
shoulder-relative method: overhead height/drop and arm-speed ratios can propose
serve geometry votes, but groundstroke geometry alone does not vote. The JSON's
`geometry_coordinates` states which method ran; court Y is never assumed for
unaligned motion.

### 2. Find the racket and compare it with the 2D wrists

Images come only from `--higher_res_dir/<clip>.mp4`. GVHMR's frame metadata
selects the same frame range as the 3D motion. Its cached player boxes select
an expanded image crop around that player. The pretrained YOLO model marks the
pixels belonging to each racket in this crop, keeping detections with a score
of at least 0.35. It checks every third frame for general coverage, and **every
frame within 0.6 seconds before/after each candidate peak**. Overlapping ranges
are combined so no frame runs through the detector twice. This extra sampling
also runs without `--verbose`; debug rendering does not change inference.

The wrist positions and their reliability scores come from GVHMR's
`vitpose_raw.pt`, rescaled to the original video's dimensions. For each wrist,
the script measures the shortest distance to the racket's marked pixels.
These distances are divided by the player's image-box height.

If there are exactly two racket detections, a likely shadow can be ignored.
The lower detection must be at least 0.10 player heights below the other, within
0.18 player heights of a reliably detected ankle, and at least 0.05 player
heights farther from the nearest reliable wrist than the upper detection.
The upper detection must be within 0.12 player heights of a reliable wrist.
Ankle/wrist scores must be at least 0.5. Lower position alone is insufficient:
a low racket that is as close to a wrist as the upper detection is retained.
All masks are still saved, including the flag identifying rejected shadows.

A frame supports one hand only when:

- Exactly one racket is within 0.12 player heights of either wrist.
- One wrist is within that distance and the other is more than 0.20 player
  heights away from the racket.
- The wrists are more than 0.20 player heights apart in the image.
- Both wrist reliability scores are at least 0.5.

Two wrists near the racket, multiple nearby rackets, or uncertain wrists produce
no hand choice for that frame. If the model misses the handle, the wrist may be
too far from the marked racket pixels and the frame is rejected. The reported
hand count therefore means **wrists near the racket**, not confirmed gripping
hands. Unchecked frames supply no racket evidence.

### 3. Make one hand choice for each shot

Only accepted visual frames inside the shot window count. Each frame's weight
is its racket score multiplied by the lower wrist reliability score. One hand
must have at least three accepted frames and at least 80% of the total weight.

For court-aligned motion, visible holding is counted only if that arm also has
a supported swing: the one-arm separation/direction checks above, forward speed
of at least 4, horizontal span at least 0.8, and elbow change greater than -15
degrees (or an overhead sequence). This is weaker than the geometry-only gate,
so images can rescue a weaker but identifiable stroke. Walking with the racket,
a transfer, or a fast downward celebration cannot vote from holding alone.

That shot contributes:

- **1 vote** from a supported visual stroke.
- **0.75 votes** from a strong geometry-only overhead: the optional toss supports
  it, or elbow opening is at least 35 degrees and descent at least 1 torso length.
  A strong geometry-only groundstroke also receives 0.75 votes: forward velocity
  at least 10, elbow opening at least 35 degrees, reach increase at least 0.2,
  horizontal span at least 2, wrist separation at least 1.5 shoulder widths, and
  velocity cosine at most 0.25. For at least 0.1 seconds consecutively around the
  attack, the hitting wrist must retain at least 60% of its peak forward velocity
  while the other wrist moves forward less than half as fast.
- **0.5 votes** from another accepted geometry-only overhead or groundstroke.

The faster off-hand does not override a visually supported racket arm. Opposing
supported visual and geometric hand choices within a stroke cause a conflict.
Low 2D wrist confidence prevents visual votes, but does **not** veto independently
supported court-aligned geometry. Reconstructed 3D motion is still an estimate,
so these geometric checks are not calibrated confidence probabilities.

### 4. Make the final video decision

Require one supported visual stroke, one strong geometry-only overhead or groundstroke, or at
least two separate accepted events supporting the winning hand. At least
**two thirds** of total vote weight must favor that hand. Opposing supported
visual stroke choices cause `unknown`; carrying observations do not. Geometry
cannot overturn an opposing supported visual choice. Missing or insufficient
evidence also produces `unknown`.

The TP CSV supplies frame alignment and stored ball coordinates. Neither its
ball positions nor its homography is read for handedness scoring. Court
alignment already present in the corrected 3D motion **is** used.

## Reading metrics.png

Every panel uses the same horizontal axis: seconds since the start of the
selected motion, not seconds since the start of the original full video.
Blue means the anatomical left hand and orange the right hand in the panels
that compare hands. A tall spike alone does not establish handedness.

Read the panels from top to bottom (the final two appear for court-aligned motion):

| Panel | Lines and dots | How to interpret it |
| --- | --- | --- |
| Wrist speed | Blue/orange continuous lines: shoulder-relative 3D wrist speed, in torso lengths per second. | Peaks propose shot windows. A larger value means more arm movement relative to the torso, not necessarily a faster racket in the court. |
| Wrist above shoulder | Blue/orange continuous lines: each wrist's height above its shoulder, divided by torso length. | Zero means shoulder height; negative means below it. An overhead rise followed by a drop can support a serve-like movement. |
| Wrist to racket mask | Blue/orange dots: each wrist's distance to the associated racket outline, divided by the player's image height. Dashed gray line: 0.12; dotted gray line: 0.20. | To choose one hand, its dot must be below 0.12 and the other hand's above 0.20, with the other checks also passing. Zero means the wrist lies inside the marked racket area. Missing dots mean no usable association or an unchecked frame, not zero distance. |
| Proximity count / separation | Blue dots: how many wrists are near the associated racket. Faint continuous line: distance between the wrists in 3D, divided by torso length. | Dots at 1 indicate one nearby wrist; 2 is ambiguous; -1 means no unique usable association. Here blue dots are counts, **not left-hand votes**. The continuous line uses different units from the dots: it measures separation, not a hand count. |
| Model scores | Blue/orange continuous lines: raw left/right wrist reliability. Green dots: associated racket detection score. Dashed gray line: wrist cutoff 0.5. | Both wrist lines must be at least 0.5 for a visual hand choice. Green dots show that a racket was associated, not that all hand checks passed. These scores are not measured probabilities of correctness. |

For court-aligned motion there are two additional panels:

- **Toward-net velocity:** blue/orange lines show signed wrist Y velocity relative
  to the pelvis. Positive means toward the net, negative means withdrawing.
  A fast rightward orange peak paired with a negative blue value can distinguish
  a right-handed swing from the withdrawing left arm; line color, not screen
  position, identifies the hand.
- **Wrist above head:** zero is head height. An earlier rise of one arm followed
  by the other arm's hitting sequence supports a serve. An overhead without that
  earlier rise can still qualify as a smash.

Vertical shaded bands show the proposed shot windows. A **blue band** supplied
a left-hand vote; an **orange band** a right-hand vote; a **gray band** supplied
no vote. Gray does not mean that no shot happened. Labels in the top panel show
the movement guess and which evidence was used: `visual_and_geometry`,
`visual`, `serve_geometry`, `stroke_geometry`, `none`, or `conflict`.

For a rejected gray window, first look for missing distance dots, then wrist
scores below 0.5, then both wrists near the racket or too few usable frames.
The debug video shows the exact frame checks and rejection reasons. The title's
agreement value counts accepted shot votes only; an unknown clip can still
have agreement 1.0 if it has too little total evidence to be accepted.

## Debug video

Add `--verbose` to the command to write `handedness/debug.mp4`. It shows the
entire selected frame range at the original playback speed, resized to at most
960 pixels wide, encoded as H.264/YUV420p for VS Code and browser playback.
A compact black panel at the top left shows the final hand, motion/source frame
numbers, candidate stroke and its hand vote, and whether the racket is near one
or both wrists. If the stroke supplies no vote, it adds one plain-language reason.
Scores, thresholds, velocities, and phase measurements stay in `metrics.png`
and `diagnostics.npz`. Shot decisions use the complete shot window, so this is
an offline explanation rather than a live prediction.

Blue `L` marks the left wrist, orange `R` the right, and yellow outlines detected
rackets. Ignored likely shadows have thin gray outlines. The video omits arm
lines, the player box, and numerical labels to leave the action visible.
All points come from the cached 2D pose; these are not
reprojected 3D joints. Racket outlines appear only on frames actually checked
by the detector. No old outline is carried onto a later unchecked frame.

The renderer reads the original video a second time and uses the existing
detection results; it never runs the model again or changes the decision.
Without `--verbose`, this extra decoding/drawing/encoding does not run.
Actual ball contact, definite forehand/backhand labels, and confirmed grip counts
are not available from the current calculations.

## Outputs

- `handedness.json`: final `left`, `right`, or `unknown` decision, reason,
  event scores/votes, phase checks/rejection reasons, thresholds, model version
  and input SHA-256 fingerprints. Schema version 2 adds court-phase diagnostics.
- `diagnostics.npz`: full-rate 3D joints, normalized wrist trajectories/speeds,
  elbow angles, wrist separation, source-video keypoints/boxes, frame mappings, visual
  sampling/association results, mask distances and detection confidence.
- `metrics.png`: wrist speed, overhead reach, racket distances, apparent nearby
  wrist count, model scores, and stroke windows colored by their final evidence.
- `debug.mp4` (with `--verbose`): source video with the detection points,
  racket outlines, measurements, and rejection reasons described above.

NPZ arrays load with `np.load(path, allow_pickle=False)`. All hand-indexed arrays
use `[left, right]`; `visual_hand=-1` means no accepted hand. `nearby_hand_count=-1`
means no unique associated racket (including unsampled frames), **not** zero
hands. Use `visual_sampled` to distinguish these cases. Missing distances/boxes
are NaN. `racket_polygon_xy` stores all candidate mask vertices in source-video pixels;
polygon `i` uses vertices `[offsets[i]:offsets[i+1]]`, with motion-frame index in
`racket_polygon_frame[i]` and score in `racket_candidate_confidence[i]`.
`racket_candidate_shadow_rejected[i]` identifies a mask excluded as a likely
shadow; its vertices are retained for inspection.

Court-phase arrays include `wrists_pelvis`, `wrist_velocity_pelvis`,
`wrist_height_above_head_torso`, `arm_reach_torso`,
`wrist_separation_shoulders`, and `arm_velocity_cosine`. `event_attack_frames`,
`event_toss_support`, `event_strong_overhead`, `event_strong_groundstroke`,
`event_stroke_support`, and
`event_phase_*` explain each event's geometric measurements. All frame numbers
index the selected motion. JSON events also contain readable `geometry_rejections`.
The `event_phase_extension_start_frame`, `event_phase_extension_peak_frame`, and
`event_phase_reach_peak_frame` arrays identify the measured opening phase;
`event_phase_elbow_recovery_degrees` records how far the arm has folded since
that extension peak at the attack frame.

A correct-looking hand line, racket-distance dot, or even one colored vote band
does not guarantee a final label: ordinary geometry-only strokes still require
repetition unless they meet all strong-stroke checks. Read the final title and
event evidence alongside the per-frame measurements.

`visual_track_id` links associated racket boxes across gaps of at most 0.2 seconds
when their player-relative centers move at most 0.75 player heights. A hand change
is allowed within a track. It is a lightweight continuity diagnostic, not a grip
estimator, and does not add votes or fill missed detections. IDs are -1 on frames
without a measured association.

Run the CPU logic tests with:

```bash
conda run -n gvhmr python -m unittest discover \
  -s vid2player3d/uhc/utils/tests -p 'test_label_motion_handedness.py'
```

### Keeping labels through retargeting and training

Converted XYZ and retargeted MotionLib folders use the same low-level loading
path. Before merging library parts, the loader attaches one compact handedness
record per motion. Embedded `_motion_handedness` records take precedence; older
converted files read their existing `handedness/handedness.json` beside the
library instead. The loader changes only its in-memory object, so labeling does
not need to rewrite the motion file.

Retargeting preserves those records in its saved MotionLib parts and writes a
small `handedness.json` mapping sequence names to records. If the label reports
live under another original motion root, pass
`--handedness-root data/motion_lib_4` to `retarget_motion_lib.py`. Matching uses
sequence names, including the producer's optional `0-` prefix, rather than player
names inferred from match filenames.

Each record contains `handedness` (`left`, `right`, or `unknown`), `status`
(`detected`, `missing`, or `overridden`), `reason`, `agreement`, and `report_path`.
Agreement is the detector's vote agreement, not a calibrated probability.
The original report retains detailed events and frame diagnostics. A missing
annotation becomes `unknown` with `status: missing`; a detector's inconclusive
result remains `unknown` with `status: detected`.

Low-level rollout exports store this record as `handedness_metadata` for the
exported motion ID. Dataset conversion carries it into each manifest sequence,
alongside the existing `handness` field used by the VAE. Conversion no longer
assumes unlabelled clips are right-handed. An explicit YAML `handness` or
converter `--handness` overrides the label (YAML takes precedence), marks the
record `overridden`, and retains the original report reference.

Only the VAE selects by hand. Set `player_handness` in its experiment options to
`['right', 'unknown']`, `['left']`, or any other nonempty combination; `None`
keeps all hands under the existing player-selection rules. Old manifests with
no hand label load as missing unknowns. Available and selected counts are
printed when loading, including how many annotations are missing.

These labels describe the player's anatomical racket hand. They do not change
coordinate-system handedness, retargeting assets, racket attachment, low-level
sampling, model inputs, or losses. In particular, preserving a left-handed label
does not change the current right-handed retargeting asset.
