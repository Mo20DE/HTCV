# DeepLabCut Keypoints to Blender Cat Rig

This phase maps 2D cat keypoints from DeepLabCut onto a Blender cat rig. The pipeline imports and animates the detected keypoints, aligns them with the supplied model, and connects the four paws to the corresponding rig helper bones using animated `Copy Location` constraints.

## Files

| File | Purpose |
|---|---|
| `keypoints_to_blender_cat_rig_pipeline.py` | Complete Blender mapping pipeline |
| `Cat_Simple_Anim_Original.blend` | Original cat model and rig used as pipeline input |
| `sample_cat_dlc_keypoints.json` | Sample input with 172 frames and 39 keypoints per frame |
| `sample_cat_video_with_dlc_keypoints.mp4` | Optional visualization of the detected keypoints |

The `.blend` file, pipeline script, and JSON file are sufficient to reproduce the mapping. DeepLabCut is only required to generate keypoints for additional videos.

## Requirements

- Blender with Python support (tested with Blender 5.1.1)
- No separate Python environment or pip packages are required

## Run the complete pipeline

**Run from:** the repository root (`HTCV-Repo/`). Replace the Blender executable path if Blender is installed elsewhere:

```bash
/Applications/Blender.app/Contents/MacOS/Blender \
  --background "keypoints-to-blender-cat-rig/Cat_Simple_Anim_Original.blend" \
  --python "keypoints-to-blender-cat-rig/keypoints_to_blender_cat_rig_pipeline.py" -- \
  --save
```

By default, the script reads `sample_cat_dlc_keypoints.json`, runs the complete constraint mapping, and writes `outputs/Cat_Simple_Anim_DLC_Mapped.blend`. On Linux or Windows, use the local Blender executable instead of `/Applications/Blender.app/Contents/MacOS/Blender`. The pipeline creates the output directory automatically and does not overwrite the original model.

Expected summary:

```text
Frames: 172
Keypoints: 36
Mapped constraints: 4 / 4
Timeline: 1 - 172
```

Three consistently displaced detections (`right_antler_end`, `left_antler_end`, and `tail_end`) are excluded, leaving 36 animated keypoint objects. The names and indices follow the official SuperAnimal-Quadruped 39-keypoint output order.

## Pipeline steps

1. Validate the JSON structure and the order of all 39 keypoints.
2. Convert the 2D image coordinates to Blender X/Z coordinates.
3. Hide detections whose likelihood is below `0.7`.
4. Create and animate the `DLC_Keypoints` collection.
5. Rotate, scale, align, and center the keypoints relative to the `Arm_Cat` rig.
6. Smooth and limit the paw motion.
7. Create four animated leg targets and connect them to the helper bones.
8. Save the mapped Blender file when `--save` is supplied.

Because the camera view and Blender model are mirrored, the four constraints map `front_right_paw` to `Helper_foot_f.L`, `front_left_paw` to `Helper_foot_f.R`, `back_right_paw` to `Helper_claw_b.L`, and `back_left_paw` to `Helper_claw_b.R`.

## Use a different keypoint file

Pass any compatible JSON file with `--json` and select a separate output path:

```bash
/Applications/Blender.app/Contents/MacOS/Blender \
  --background "keypoints-to-blender-cat-rig/Cat_Simple_Anim_Original.blend" \
  --python "keypoints-to-blender-cat-rig/keypoints_to_blender_cat_rig_pipeline.py" -- \
  --json "/absolute/path/to/new_keypoints.json" \
  --output "keypoints-to-blender-cat-rig/outputs/new_mapping.blend" \
  --mapping-mode constraints --save
```

The JSON must use the same structure and exact 39-keypoint order expected by `BODY_PART_NAMES`. The conversion is calibrated for 1920x1080 input and for the supplied `Arm_Cat` rig. Another resolution or rig requires adjustment of the coordinate constants or bone mapping in the script.

## Useful options

- `--mapping-mode constraints`: run the complete paw-to-rig mapping (default)
- `--mapping-mode visual`: import and align the keypoints without rig constraints
- `--max-frames N`: process only the first `N` frames
- `--min-likelihood VALUE`: change the confidence threshold
- `--keypoint-scale VALUE`: override automatic keypoint scaling
- `--no-arm-align`: keep the armature's original alignment
- `--no-center-world`: do not center the result around the world origin
- `--rotation-z VALUE`: change keypoint rotation around the Z axis
- `--save`: save the result to the path given by `--output`

## Scope and limitations

- This is a planar 2D-to-rig mapping, not a true 3D reconstruction.
- Only the four paws drive the rig; the remaining keypoints support visualization, scaling, and alignment.
- Low-confidence frames are hidden but not interpolated. Target smoothing can therefore include the last stored keypoint position.
- The pipeline replaces previously generated `DLC_Keypoints`, `DLC_LegTargets`, and `DLC_Cat_*` constraints in the opened scene. Use the original model as input and write the result to a separate output file.

<sub>AI assistance: Generative AI supported implementation and documentation; submitted code and results were reviewed and tested.</sub>
