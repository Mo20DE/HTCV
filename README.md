# Cat Behavior Analysis and Blender Rig Mapping

This repository contains one HTCV seminar project with two phases based on 2D cat keypoints generated with DeepLabCut SuperAnimal-Quadruped. The first phase estimates cat behavior; the second maps the detected motion onto a Blender cat rig.

## Project phases

| Phase | Description | Documentation |
|---|---|---|
| 1. Behavior estimation | Extracts motion and pose features from keypoints and classifies each frame as **Walking**, **Sitting**, or **Resting** with a Random Forest. | [README](behavior%20estimation/README.md) · [PDF](behavior%20estimation/README.pdf) |
| 2. Blender rig mapping | Imports and animates 2D keypoints in Blender and connects the four paws to rig helper bones. | [README](keypoints-to-blender-cat-rig/README.md) |

DeepLabCut is not required to reproduce the included examples because the keypoint JSON files are provided. It is only needed to process new videos.

## Phase 1: Behavior estimation

**Working directory:** `behavior estimation/`

From the repository root, first enter the phase directory:

```bash
cd "behavior estimation"
```

Then run the following commands from `behavior estimation/`:

```bash
conda env create -f environment.yml
conda activate cat-behavior
python example.py
```

A Python 3.10 environment with `python -m pip install -r requirements.txt` can be used instead of Conda. The example creates a labeled feature CSV, trains a model, predicts all three supplied test clips, and writes all generated files to `behavior estimation/outputs/`. The current result is 512/749 correct test frames (68.4%): walking and resting are recognized, while the independent sitting clip is misclassified as walking.

## Phase 2: Blender rig mapping

**Run from:** the repository root (`HTCV-Repo/`) with Blender 5.1.1 or a compatible version.

```bash
/Applications/Blender.app/Contents/MacOS/Blender \
  --background "keypoints-to-blender-cat-rig/Cat_Simple_Anim_Original.blend" \
  --python "keypoints-to-blender-cat-rig/keypoints_to_blender_cat_rig_pipeline.py" -- \
  --save
```

Replace the Blender executable path on Linux or Windows. The command processes 172 frames, creates 36 animated keypoint objects and four paw constraints, and saves `keypoints-to-blender-cat-rig/outputs/Cat_Simple_Anim_DLC_Mapped.blend`.

## Scope

The supplied data is intended for reproducibility and demonstration. Only one training recording is available per behavior, so source-grouped cross-validation cannot be estimated and the failed sitting test demonstrates limited viewpoint/posture generalization. The Blender phase performs planar 2D-to-rig mapping rather than true 3D reconstruction. See the phase-specific READMEs for labeling, custom inputs, options, and limitations.

<sub>AI assistance: Generative AI supported implementation and documentation; submitted code and results were reviewed and tested.</sub>
