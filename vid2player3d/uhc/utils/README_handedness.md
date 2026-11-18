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

The joint positions in `--video/mlib_part_*.pth` provide wrist movement, arm
height and the distance between the hands. The script slightly smooths these
positions. It measures each wrist relative to its shoulder and turns the
coordinates with the torso, so running across the court or turning around does
not by itself look like an arm swing. Distances are divided by the player's
pelvis-to-chest length, called a **torso length** below.

A wrist-speed peak above 2 torso lengths per second starts a possible shot.
Peaks must stand out by at least 1 torso length per second and be at least
0.6 seconds apart. The script examines about 0.35 seconds before and 0.45 seconds
after each peak. Overlapping shot windows are split between their peaks.

For each arm, it calculates:

- **Speed:** the 90th percentile of wrist speed in that window.
- **Travel:** the size of the wrist's movement in the three torso-relative
  directions, combined into one distance. This is the span of its positions,
  not the total distance along its path.
- **Height:** the highest wrist position above its shoulder before the peak.
- **Drop:** how far below that height the wrist goes after the peak.
- **Hand separation:** the fraction of frames where the wrists are more than
  0.65 torso lengths apart.

A serve score multiplies arm speed by two factors: overhead height and later
downward movement. The height factor grows from 0 at 0.35 torso lengths to 1 at
1.15; the drop factor grows from 0 to 1 over 0.8 torso lengths. Values outside
these ranges are capped at 0 or 1. A shot is called `serve_like` when the larger
serve score is at least 2 and a wrist reaches more than 0.6 torso lengths above
its shoulder. Otherwise it is called `groundstroke_like`. These names describe
the movement; they do not confirm that the player hit the ball.

For a groundstroke, each arm's score is speed × travel (capped at 1) × hand
separation. A possible 3D racket-hand choice needs a score of at least 2, travel
of at least 0.5 torso lengths, and a score at least 1.7 times the other arm's
score (with the other score floored at 0.25). Speeds of 35 torso lengths per
second or more reject that choice as implausible.

### 2. Find the racket and compare it with the 2D wrists

Images come only from `--higher_res_dir/<clip>.mp4`. GVHMR's frame metadata
selects the same frame range as the 3D motion. Its cached player boxes select
an expanded image crop around that player. The pretrained YOLO model marks the
pixels belonging to each racket in this crop, keeping detections with a score
of at least 0.35. It normally checks every third frame, plus the shot peaks and
two frames on either side.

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

That shot then contributes:

- **1 vote** if the visible racket hand also has a 3D arm score of at least 2
  and travel of at least 0.5 torso lengths. Groundstrokes additionally require
  separated wrists for at least 60% of the window. The other arm may be faster;
  that alone does not invalidate a visible racket hand.
- **0.75 votes** if the visual hand choice passes but the 3D support does not.
- **0.5 votes without a visual choice** only for a serve-like shot whose 3D
  hand choice passes, whose arm-score ratio is at least 2.5, and whose wrists
  are reliable in at least 70% of frames. Ordinary groundstroke movement alone
  cannot establish handedness.

A strong serve-based choice that contradicts the visual hand, with no 3D
support for that visual hand, is recorded as conflicting evidence.

### 4. Make the final video decision

The script requires either one shot supported by both image and 3D evidence,
or at least two shots that supply votes. At least **two thirds** of the vote
weight must favor the same hand. A visual vote of 1 can outweigh an opposing
geometry-only vote of 0.5.

Opposing image-based shot choices still cause `unknown`, as does the within-shot
serve/image conflict described above. Geometry-only votes cannot overturn an
image-based choice. Ties and missing or insufficient evidence also cause
`unknown`. Agreement is a measure of consistency, not a measured probability
that the label is correct.

The TP CSV supplies frame alignment and stored ball coordinates. Ball positions
and court homographies do **not** affect the handedness decision.

## Reading metrics.png

Every panel uses the same horizontal axis: seconds since the start of the
selected motion, not seconds since the start of the original full video.
Blue means the anatomical left hand and orange the right hand in the panels
that compare hands. A tall spike alone does not establish handedness.

Read the five panels from top to bottom:

| Panel | Lines and dots | How to interpret it |
| --- | --- | --- |
| Wrist speed | Blue/orange continuous lines: shoulder-relative 3D wrist speed, in torso lengths per second. | Peaks propose shot windows. A larger value means more arm movement relative to the torso, not necessarily a faster racket in the court. |
| Wrist above shoulder | Blue/orange continuous lines: each wrist's height above its shoulder, divided by torso length. | Zero means shoulder height; negative means below it. An overhead rise followed by a drop can support a serve-like movement. |
| Wrist to racket mask | Blue/orange dots: each wrist's distance to the associated racket outline, divided by the player's image height. Dashed gray line: 0.12; dotted gray line: 0.20. | To choose one hand, its dot must be below 0.12 and the other hand's above 0.20, with the other checks also passing. Zero means the wrist lies inside the marked racket area. Missing dots mean no usable association or an unchecked frame, not zero distance. |
| Proximity count / separation | Blue dots: how many wrists are near the associated racket. Faint continuous line: distance between the wrists in 3D, divided by torso length. | Dots at 1 indicate one nearby wrist; 2 is ambiguous; -1 means no unique usable association. Here blue dots are counts, **not left-hand votes**. The continuous line uses different units from the dots: it measures separation, not a hand count. |
| Model scores | Blue/orange continuous lines: raw left/right wrist reliability. Green dots: associated racket detection score. Dashed gray line: wrist cutoff 0.5. | Both wrist lines must be at least 0.5 for a visual hand choice. Green dots show that a racket was associated, not that all hand checks passed. These scores are not measured probabilities of correctness. |

Vertical shaded bands show the proposed shot windows. A **blue band** supplied
a left-hand vote; an **orange band** a right-hand vote; a **gray band** supplied
no vote. Gray does not mean that no shot happened. Labels in the top panel show
the movement guess and which evidence was used: `visual_and_geometry`,
`visual`, `serve_geometry`, `none`, or `conflict`.

For a rejected gray window, first look for missing distance dots, then wrist
scores below 0.5, then both wrists near the racket or too few usable frames.
The debug video shows the exact frame checks and rejection reasons. The title's
agreement value counts accepted shot votes only; an unknown clip can still
have agreement 1.0 if it has too little total evidence to be accepted.

## Debug video

Add `--verbose` to the command to write `handedness/debug.mp4`. It shows the
entire selected frame range at the original playback speed, resized to at most
960 pixels wide, encoded as H.264/YUV420p for VS Code and browser playback.
A black panel at the top left shows the final decision,
motion/source frame numbers, possible shot type, wrist proximity count, wrist
reliability, distances, 3D scores, and the failed checks behind an ambiguous
decision. Shot decisions use the complete shot window, so this is an offline
explanation rather than a live prediction.

Blue marks the left shoulder/elbow/wrist, orange the right, and yellow outlines
detected rackets. Ignored likely shadows are outlined in gray and labeled.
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
  event scores/votes, thresholds, model version and input SHA-256 fingerprints.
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

Run the CPU logic tests with:

```bash
conda run -n gvhmr python -m unittest discover \
  -s vid2player3d/uhc/utils/tests -p 'test_label_motion_handedness.py'
```
