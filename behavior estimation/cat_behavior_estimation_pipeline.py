"""
Cat Behavior Classification Pipeline
=====================================
Usage:
  1. Label:    python cat_behavior_estimation_pipeline.py label <file.json>
  2. Train:    python cat_behavior_estimation_pipeline.py train <labels.csv>
  3. Predict:  python cat_behavior_estimation_pipeline.py predict <file.json> --no-show

Default inputs and outputs are resolved relative to this script.
"""

import argparse
import json, os, pickle, csv
import warnings
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import Counter

# Official DeepLabCut SuperAnimal-Quadruped 39-keypoint output order.
# The JSON format contains arrays without names, so this schema is the single
# source of truth for both validation and feature extraction.
BODY_PART_NAMES = (
    "nose",
    "upper_jaw",
    "lower_jaw",
    "mouth_end_right",
    "mouth_end_left",
    "right_eye",
    "right_earbase",
    "right_earend",
    "right_antler_base",
    "right_antler_end",
    "left_eye",
    "left_earbase",
    "left_earend",
    "left_antler_base",
    "left_antler_end",
    "neck_base",
    "neck_end",
    "throat_base",
    "throat_end",
    "back_base",
    "back_end",
    "back_middle",
    "tail_base",
    "tail_end",
    "front_left_thai",
    "front_left_knee",
    "front_left_paw",
    "front_right_thigh",
    "front_right_knee",
    "front_right_paw",
    "back_left_paw",
    "back_left_thigh",
    "back_right_thai",
    "back_left_knee",
    "back_right_knee",
    "back_right_paw",
    "belly_bottom",
    "body_middle_right",
    "body_middle_left",
)
BODY_PART_INDEX = {name: index for index, name in enumerate(BODY_PART_NAMES)}

NOSE = BODY_PART_INDEX["nose"]
NECK_BASE = BODY_PART_INDEX["neck_base"]
BACK_BASE = BODY_PART_INDEX["back_base"]
BACK_MIDDLE = BODY_PART_INDEX["back_middle"]
TAIL_BASE = BODY_PART_INDEX["tail_base"]
TAIL_END = BODY_PART_INDEX["tail_end"]
FRONT_LEFT_PAW = BODY_PART_INDEX["front_left_paw"]
FRONT_RIGHT_PAW = BODY_PART_INDEX["front_right_paw"]
BACK_LEFT_PAW = BODY_PART_INDEX["back_left_paw"]
BACK_RIGHT_PAW = BODY_PART_INDEX["back_right_paw"]
FRONT_LEFT_UPPER = BODY_PART_INDEX["front_left_thai"]
FRONT_RIGHT_UPPER = BODY_PART_INDEX["front_right_thigh"]
BACK_LEFT_UPPER = BODY_PART_INDEX["back_left_thigh"]
BACK_RIGHT_UPPER = BODY_PART_INDEX["back_right_thai"]

TORSO = [NECK_BASE, BACK_BASE, BACK_MIDDLE, TAIL_BASE]
CAT_BBOX_KEYPOINTS = [
    index
    for index, name in enumerate(BODY_PART_NAMES)
    if "antler" not in name
]

FEATURE_NAMES = (
    "speed",
    "smoothed_speed",
    "aspect",
    "paw_head_norm",
    "tail_angle",
    "spine_len_norm",
    "front_paw_spread",
    "back_paw_spread",
    "fore_hind_upper_dist",
)

CONF_THRESH = 0.4
BEHAVIORS   = ["Walking", "Sitting", "Resting"]
COLORS      = {"Walking": "#4CAF50", "Sitting": "#2196F3", "Resting": "#FF9800"}
BASE_DIR    = Path(__file__).resolve().parent
LABELS_FILE = BASE_DIR / "cat_labels.csv"
MODEL_FILE  = BASE_DIR / "cat_model.pkl"
OUTPUT_DIR  = BASE_DIR / "outputs"


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_json(path):
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty list of frames")

    frame_points = []
    for frame_index, frame in enumerate(data):
        try:
            points = frame["bodyparts"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(
                f"{path}: frame {frame_index} does not contain bodyparts[0]"
            ) from exc

        if len(points) != len(BODY_PART_NAMES):
            raise ValueError(
                f"{path}: frame {frame_index} has {len(points)} keypoints; "
                f"expected {len(BODY_PART_NAMES)} in SuperAnimal-Quadruped order"
            )
        if any(not isinstance(point, (list, tuple)) or len(point) < 3 for point in points):
            raise ValueError(
                f"{path}: frame {frame_index} contains an invalid [x, y, confidence] point"
            )
        frame_points.append(points)

    N = len(frame_points)
    kp = np.asarray(frame_points, dtype=float)
    x, y, c = kp[:,:,0], kp[:,:,1], kp[:,:,2]
    x = np.where(c > CONF_THRESH, x, np.nan)
    y = np.where(c > CONF_THRESH, y, np.nan)
    return x, y, c, N


def _nanmean(values, axis=None):
    """Compute a NaN-aware mean without warning for fully missing keypoints."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(values, axis=axis)


def _nanrange(values):
    """Compute the per-frame coordinate range while preserving all-NaN rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmax(values, axis=1) - np.nanmin(values, axis=1)


def _interpolate_missing(values, fallback=0.0):
    """Linearly interpolate a 1D trajectory and fill fully missing data safely."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    if not np.any(valid):
        return np.full(values.shape, fallback, dtype=float)
    indices = np.arange(values.size)
    return np.interp(indices, indices[valid], values[valid])


def _rolling_mean(values, radius=1):
    """Centered rolling mean without artificial zero padding at clip boundaries."""
    values = np.asarray(values, dtype=float)
    window = np.ones(2 * radius + 1, dtype=float)
    start = radius
    stop = start + values.size
    totals = np.convolve(values, window, mode="full")[start:stop]
    counts = np.convolve(np.ones(values.size), window, mode="full")[start:stop]
    return totals / counts


def _normalized_distance(x, y, first, second, body_width):
    return np.hypot(x[:, first] - x[:, second], y[:, first] - y[:, second]) / body_width


def _impute_feature_matrix(features):
    """Median-impute each feature column; use conservative fallbacks if all values are missing."""
    fallbacks = np.array([0.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.3, 0.3, 0.5])
    features = np.asarray(features, dtype=float).copy()
    for column in range(features.shape[1]):
        valid = np.isfinite(features[:, column])
        fill_value = np.median(features[valid, column]) if np.any(valid) else fallbacks[column]
        features[~valid, column] = fill_value
    return features


# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_features(x, y):
    """
    Returns feature matrix of shape (N_frames, n_features).

    Features:
      - speed              : centroid displacement per frame
      - aspect             : bounding-box h/w ratio
      - paw_head_norm      : min(front paw – nose) / body_width
      - tail_angle         : angle of tail relative to spine
      - spine_length_norm  : nose–tail_base distance / body_width
      - front_paw_spread   : distance between front paws / body_width
      - back_paw_spread    : distance between back paws / body_width
      - fore_hind_upper_dist: distance between fore/hind upper-leg centers / body_width
      - smoothed_speed     : 3-frame rolling mean of speed
    """
    N = x.shape[0]

    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != len(BODY_PART_NAMES):
        raise ValueError(
            f"Expected x/y arrays shaped (frames, {len(BODY_PART_NAMES)}), got {x.shape} and {y.shape}"
        )

    # Cat-specific bounds exclude antler landmarks, which do not exist on cats
    # and can otherwise create extreme false bounding boxes.
    bw = _nanrange(x[:, CAT_BBOX_KEYPOINTS])
    bh = _nanrange(y[:, CAT_BBOX_KEYPOINTS])
    body_width = np.where(np.isfinite(bw) & (bw >= 1.0), bw, np.nan)

    # Centroid speed
    cx = _interpolate_missing(_nanmean(x[:, TORSO], axis=1))
    cy = _interpolate_missing(_nanmean(y[:, TORSO], axis=1))
    speed = np.sqrt(np.diff(cx, prepend=cx[0])**2 + np.diff(cy, prepend=cy[0])**2)

    # Smoothed speed (3-frame window)
    smoothed_speed = _rolling_mean(speed, radius=1)

    # Aspect ratio
    aspect = bh / body_width

    # Paw–nose distance (normalized)
    left_paw_head = _normalized_distance(x, y, FRONT_LEFT_PAW, NOSE, body_width)
    right_paw_head = _normalized_distance(x, y, FRONT_RIGHT_PAW, NOSE, body_width)
    paw_head = np.fmin(left_paw_head, right_paw_head)

    # Tail angle relative to spine (neck_base → tail_base and tail_base → tail_end)
    tail_angle = np.full(N, np.nan)
    for i in range(N):
        nx, ny = x[i, NECK_BASE], y[i, NECK_BASE]
        tx, ty = x[i, TAIL_BASE], y[i, TAIL_BASE]
        tex, tey = x[i, TAIL_END], y[i, TAIL_END]
        if any(np.isnan([nx, ny, tx, ty, tex, tey])):
            continue
        spine_vec = np.array([tx - nx, ty - ny])
        tail_vec  = np.array([tex - tx, tey - ty])
        cos_a = np.dot(spine_vec, tail_vec) / (np.linalg.norm(spine_vec) * np.linalg.norm(tail_vec) + 1e-6)
        tail_angle[i] = np.arccos(np.clip(cos_a, -1, 1))

    # Nose-to-tail-base length, normalized by the cat bounding-box width.
    spine_len = _normalized_distance(x, y, NOSE, TAIL_BASE, body_width)

    # Front paw spread
    front_spread = _normalized_distance(
        x, y, FRONT_LEFT_PAW, FRONT_RIGHT_PAW, body_width
    )

    # Back paw spread
    back_spread = _normalized_distance(
        x, y, BACK_LEFT_PAW, BACK_RIGHT_PAW, body_width
    )

    # SuperAnimal provides upper-leg landmarks rather than literal shoulder/hip
    # joints. Their centers form an anatomically honest fore-to-hind distance.
    fore_x = _nanmean(x[:, [FRONT_LEFT_UPPER, FRONT_RIGHT_UPPER]], axis=1)
    fore_y = _nanmean(y[:, [FRONT_LEFT_UPPER, FRONT_RIGHT_UPPER]], axis=1)
    hind_x = _nanmean(x[:, [BACK_LEFT_UPPER, BACK_RIGHT_UPPER]], axis=1)
    hind_y = _nanmean(y[:, [BACK_LEFT_UPPER, BACK_RIGHT_UPPER]], axis=1)
    fore_hind_dist = np.hypot(fore_x - hind_x, fore_y - hind_y) / body_width

    features = np.stack([
        speed,
        smoothed_speed,
        aspect,
        paw_head,
        tail_angle,
        spine_len,
        front_spread,
        back_spread,
        fore_hind_dist,
    ], axis=1)

    return _impute_feature_matrix(features), list(FEATURE_NAMES)


# ══════════════════════════════════════════════════════════════════════════════
# 3. INTERACTIVE LABELING TOOL
# ══════════════════════════════════════════════════════════════════════════════

def label_video(json_path, labels_file=LABELS_FILE, output_dir=OUTPUT_DIR):
    json_path = Path(json_path)
    labels_file = Path(labels_file)
    output_dir = Path(output_dir)
    x, y, conf, N = load_json(json_path)
    features, feat_names = extract_features(x, y)

    speed       = features[:, 0]
    aspect      = features[:, 2]
    paw_head    = features[:, 3]

    print(f"\nLoaded {N} frames from {json_path}")
    print("=" * 60)
    print("For each frame range, enter the behavior:")
    print("  w = Walking  |  s = Sitting  |  r = Resting")
    print("  You can label ranges like: 0-10=w  15-30=s  etc.")
    print("  Or type 'plot' to see feature plots first.")
    print("  Type 'done' when finished.\n")

    labels = {}

    # Show overview plot
    fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
    fig.suptitle(f"Feature Overview: {os.path.basename(json_path)}", fontsize=12)
    frames = np.arange(N)
    axes[0].plot(frames, speed, color='steelblue'); axes[0].set_ylabel("Speed"); axes[0].set_title("Speed")
    axes[1].plot(frames, aspect, color='orange');   axes[1].set_ylabel("h/w");   axes[1].set_title("Aspect ratio")
    axes[2].plot(frames, paw_head, color='purple'); axes[2].set_ylabel("dist");  axes[2].set_title("Paw–Nose distance (norm)")
    axes[2].set_xlabel("Frame")
    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    overview_path = output_dir / "labeling_overview.png"
    plt.savefig(overview_path, dpi=120, bbox_inches='tight')
    plt.show(block=False)
    print(f"Feature overview saved: {overview_path}\n")

    # Labeling loop
    while True:
        cmd = input("Enter range (e.g. 0-10=w) or 'done': ").strip().lower()
        if cmd == "done":
            break
        if cmd == "plot":
            plt.show()
            continue
        if "=" not in cmd:
            print("  Format: start-end=w/s/r  (e.g. 0-15=w)")
            continue
        try:
            rng, beh_key = cmd.split("=")
            beh_map = {"w": "Walking", "s": "Sitting", "r": "Resting"}
            if beh_key not in beh_map:
                print("  Use w / s / r")
                continue
            beh = beh_map[beh_key]
            if "-" in rng:
                start, end = map(int, rng.split("-"))
            else:
                start = end = int(rng)
            for i in range(start, end + 1):
                if 0 <= i < N:
                    labels[i] = beh
            print(f"  Labeled frames {start}–{end} as {beh} ({len(labels)} total labeled)")
        except Exception as e:
            print(f"  Error: {e}")

    plt.close('all')

    if not labels:
        print("No labels entered. Exiting.")
        return

    # Append to CSV
    file_exists = labels_file.exists()
    expected_header = ["source", "frame", *feat_names, "label"]
    if file_exists:
        with open(labels_file, newline="") as existing_file:
            existing_header = next(csv.reader(existing_file), None)
        if existing_header != expected_header:
            raise ValueError(
                "Existing label CSV uses an incompatible feature schema. "
                "Choose a new --labels path or regenerate the file."
            )

    labels_file.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_file, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(expected_header)
        for frame_idx, beh in sorted(labels.items()):
            row = [os.path.basename(json_path), frame_idx] + list(features[frame_idx]) + [beh]
            writer.writerow(row)

    print(f"\nSaved {len(labels)} labels to {labels_file}")
    c = Counter(labels.values())
    for b, n in c.most_common():
        print(f"  {b:12s}: {n} frames")


# ══════════════════════════════════════════════════════════════════════════════
# 4. TRAIN
# ══════════════════════════════════════════════════════════════════════════════

def train(labels_file=LABELS_FILE, model_file=MODEL_FILE):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
    labels_file = Path(labels_file)
    model_file = Path(model_file)

    if not labels_file.exists():
        print(f"No labels found: {labels_file}")
        return

    # Load labels
    rows = []
    with open(labels_file) as f:
        reader = csv.DictReader(f)
        required_columns = {"source", "frame", *FEATURE_NAMES, "label"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                "Training CSV uses an incompatible feature schema. "
                f"Missing columns: {sorted(missing_columns)}. Recreate the labels."
            )
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError(f"Training CSV contains no rows: {labels_file}")

    feat_cols = list(FEATURE_NAMES)

    X = np.array([[float(r[c]) for c in feat_cols] for r in rows])
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["source"] for r in rows])

    if len(np.unique(y)) < 2:
        raise ValueError("Training requires at least two behavior classes")
    if not np.all(np.isfinite(X)):
        raise ValueError("Training CSV contains non-finite feature values")

    print(f"\nTraining on {len(X)} labeled frames")
    print("Class distribution:", Counter(y))

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced"
    )

    group_counts = {
        label: len(np.unique(groups[y == label]))
        for label in np.unique(y)
    }
    min_groups_per_class = min(group_counts.values())
    if min_groups_per_class >= 2:
        n_splits = min(5, min_groups_per_class)
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_val_score(
            clf,
            X,
            y,
            groups=groups,
            cv=cv,
            scoring="accuracy",
        )
        print(f"Group cross-val accuracy: {scores.mean():.2f} ± {scores.std():.2f}")
    else:
        print(
            "Group cross-validation skipped: at least two independent source clips "
            f"per class are required; found {group_counts}."
        )

    clf.fit(X, y)

    # Feature importances
    feat_imp = sorted(zip(feat_cols, clf.feature_importances_), key=lambda x: -x[1])
    print("\nFeature importances:")
    for name, imp in feat_imp:
        print(f"  {name:25s}: {imp:.3f}")

    model_file.parent.mkdir(parents=True, exist_ok=True)
    with open(model_file, "wb") as f:
        pickle.dump(
            {
                "classifier": clf,
                "schema_version": 1,
                "feature_names": feat_cols,
                "body_part_names": list(BODY_PART_NAMES),
                "confidence_threshold": CONF_THRESH,
            },
            f,
        )
    print(f"\nModel saved: {model_file}")


# ══════════════════════════════════════════════════════════════════════════════
# 5. PREDICT
# ══════════════════════════════════════════════════════════════════════════════

def predict(json_path, model_file=MODEL_FILE, output_dir=OUTPUT_DIR, show_plot=True):
    json_path = Path(json_path)
    model_file = Path(model_file)
    output_dir = Path(output_dir)

    if not model_file.exists():
        print(f"No model found: {model_file}")
        return

    with open(model_file, "rb") as f:
        model_bundle = pickle.load(f)

    if not isinstance(model_bundle, dict) or "classifier" not in model_bundle:
        raise ValueError(
            "Incompatible model file format. Train a model with the current schema."
        )
    if model_bundle.get("schema_version") != 1:
        raise ValueError("Model schema version is not supported; retrain the model")
    if model_bundle.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("Model feature schema does not match the current pipeline")
    if model_bundle.get("body_part_names") != list(BODY_PART_NAMES):
        raise ValueError("Model keypoint schema does not match SuperAnimal-Quadruped")
    if model_bundle.get("confidence_threshold") != CONF_THRESH:
        raise ValueError("Model confidence threshold does not match the current pipeline")

    clf = model_bundle["classifier"]

    x, y, conf, N = load_json(json_path)
    features, feat_names = extract_features(x, y)

    predictions = clf.predict(features)
    probas      = clf.predict_proba(features)
    classes     = clf.classes_

    print(f"\nPredictions for {json_path} ({N} frames):")
    counts = Counter(predictions)
    for beh, cnt in counts.most_common():
        print(f"  {beh:12s}: {cnt:3d} frames ({cnt/N*100:.1f}%)")

    # ── Plot ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    fig.suptitle(f"Behavior Prediction — {os.path.basename(json_path)}", fontsize=13, fontweight='bold')

    frames = np.arange(N)

    # Behavior timeline
    beh_y = {b: i for i, b in enumerate(BEHAVIORS)}
    for i, beh in enumerate(predictions):
        col = COLORS.get(beh, "#999999")
        axes[0].bar(i, 1, bottom=beh_y.get(beh, 0), color=col, width=1.0, align='edge')
    axes[0].set_yticks(range(len(BEHAVIORS)))
    axes[0].set_yticklabels(BEHAVIORS, fontsize=9)
    axes[0].set_title("Predicted Behavior")
    patches = [mpatches.Patch(color=COLORS[b], label=b) for b in BEHAVIORS]
    axes[0].legend(handles=patches, loc='upper right', fontsize=8)

    # Probability over time
    for i, cls in enumerate(classes):
        col = COLORS.get(cls, "#999999")
        axes[1].plot(frames, probas[:, i], label=cls, color=col, linewidth=1.5)
    axes[1].set_ylabel("Confidence")
    axes[1].set_title("Prediction Confidence per Class")
    axes[1].legend(fontsize=8)
    axes[1].set_ylim(0, 1)


    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{json_path.stem}_prediction.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved: {out_path}")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return predictions, probas


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def build_parser():
    parser = argparse.ArgumentParser(description="Classify cat behavior from DeepLabCut JSON keypoints.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    label_parser = subparsers.add_parser("label", help="Interactively label frames and append them to a CSV file.")
    label_parser.add_argument("json_path", type=Path)
    label_parser.add_argument("--labels", type=Path, default=LABELS_FILE)
    label_parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)

    train_parser = subparsers.add_parser("train", help="Train a Random Forest from any label CSV file.")
    train_parser.add_argument("labels_file", type=Path, help="Path to the labeled feature CSV.")
    train_parser.add_argument("--model", type=Path, default=MODEL_FILE)

    predict_parser = subparsers.add_parser("predict", help="Predict behavior for a DeepLabCut JSON file.")
    predict_parser.add_argument("json_path", type=Path)
    predict_parser.add_argument("--model", type=Path, default=MODEL_FILE)
    predict_parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    predict_parser.add_argument("--no-show", action="store_true", help="Save the plot without opening a GUI window.")

    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "label":
        label_video(args.json_path, labels_file=args.labels, output_dir=args.output_dir)
    elif args.command == "train":
        train(labels_file=args.labels_file, model_file=args.model)
    elif args.command == "predict":
        predict(
            args.json_path,
            model_file=args.model,
            output_dir=args.output_dir,
            show_plot=not args.no_show,
        )


if __name__ == "__main__":
    main()
