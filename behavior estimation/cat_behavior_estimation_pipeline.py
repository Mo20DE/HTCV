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

# ── Keypoint indices (SuperAnimal-Quadruped 39kp) ──────────────────────────
NOSE        = 0
NECK        = 11
WITHERS     = 12
BACK        = 13
TAIL_START  = 15
TAIL_MID    = 16
TAIL_END    = 17
RF_PAW      = 18
LF_PAW      = 23
RB_PAW      = 26
LB_PAW      = 30
RF_SHOULDER = 21
LF_SHOULDER = 22
RB_HIP      = 29
LB_HIP      = 33
TORSO       = [NECK, WITHERS, BACK, TAIL_START]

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
    with open(path) as f:
        data = json.load(f)
    N = len(data)
    kp = np.array([[pt for pt in frame["bodyparts"][0]] for frame in data])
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
      - spine_length_norm  : nose–tail_start distance / body_width
      - front_paw_spread   : distance between front paws / body_width
      - back_paw_spread    : distance between back paws / body_width
      - shoulder_hip_dist  : distance shoulders–hips / body_width (stride indicator)
      - smoothed_speed     : 3-frame rolling mean of speed
    """
    N = x.shape[0]

    bw = _nanrange(x)
    bh = _nanrange(y)
    bw = np.where(bw < 1, 1, bw)  # avoid div/0

    # Centroid speed
    cx = _nanmean(x[:, TORSO], axis=1)
    cy = _nanmean(y[:, TORSO], axis=1)
    speed = np.sqrt(np.diff(cx, prepend=cx[0])**2 + np.diff(cy, prepend=cy[0])**2)

    # Smoothed speed (3-frame window)
    smoothed_speed = np.convolve(speed, np.ones(3)/3, mode='same')

    # Aspect ratio
    aspect = bh / bw

    # Paw–nose distance (normalized)
    paw_head = np.full(N, np.nan)
    for i in range(N):
        if np.isnan(x[i, NOSE]):
            continue
        dists = []
        for p in [RF_PAW, LF_PAW]:
            if not np.isnan(x[i, p]):
                dists.append(np.sqrt((x[i,p]-x[i,NOSE])**2 + (y[i,p]-y[i,NOSE])**2))
        if dists:
            paw_head[i] = min(dists) / bw[i]
    paw_head = np.nan_to_num(paw_head, nan=np.nanmedian(paw_head[~np.isnan(paw_head)]) if np.any(~np.isnan(paw_head)) else 0.5)

    # Tail angle relative to spine (neck → tail_start direction)
    tail_angle = np.full(N, 0.0)
    for i in range(N):
        nx, ny = x[i, NECK], y[i, NECK]
        tx, ty = x[i, TAIL_START], y[i, TAIL_START]
        tmx, tmy = x[i, TAIL_MID], y[i, TAIL_MID]
        if any(np.isnan([nx, ny, tx, ty, tmx, tmy])):
            continue
        spine_vec = np.array([tx - nx, ty - ny])
        tail_vec  = np.array([tmx - tx, tmy - ty])
        cos_a = np.dot(spine_vec, tail_vec) / (np.linalg.norm(spine_vec) * np.linalg.norm(tail_vec) + 1e-6)
        tail_angle[i] = np.arccos(np.clip(cos_a, -1, 1))

    # Spine length (nose → tail_start) normalized
    spine_len = np.full(N, np.nan)
    for i in range(N):
        if not np.isnan(x[i, NOSE]) and not np.isnan(x[i, TAIL_START]):
            spine_len[i] = np.sqrt((x[i,NOSE]-x[i,TAIL_START])**2 + (y[i,NOSE]-y[i,TAIL_START])**2) / bw[i]
    spine_len = np.nan_to_num(spine_len, nan=np.nanmedian(spine_len[~np.isnan(spine_len)]) if np.any(~np.isnan(spine_len)) else 1.0)

    # Front paw spread
    front_spread = np.full(N, np.nan)
    for i in range(N):
        if not np.isnan(x[i, RF_PAW]) and not np.isnan(x[i, LF_PAW]):
            front_spread[i] = np.sqrt((x[i,RF_PAW]-x[i,LF_PAW])**2 + (y[i,RF_PAW]-y[i,LF_PAW])**2) / bw[i]
    front_spread = np.nan_to_num(front_spread, nan=np.nanmedian(front_spread[~np.isnan(front_spread)]) if np.any(~np.isnan(front_spread)) else 0.3)

    # Back paw spread
    back_spread = np.full(N, np.nan)
    for i in range(N):
        if not np.isnan(x[i, RB_PAW]) and not np.isnan(x[i, LB_PAW]):
            back_spread[i] = np.sqrt((x[i,RB_PAW]-x[i,LB_PAW])**2 + (y[i,RB_PAW]-y[i,LB_PAW])**2) / bw[i]
    back_spread = np.nan_to_num(back_spread, nan=np.nanmedian(back_spread[~np.isnan(back_spread)]) if np.any(~np.isnan(back_spread)) else 0.3)

    # Shoulder–hip distance (stride indicator)
    sh_dist = np.full(N, np.nan)
    for i in range(N):
        sx = _nanmean([x[i, RF_SHOULDER], x[i, LF_SHOULDER]])
        sy = _nanmean([y[i, RF_SHOULDER], y[i, LF_SHOULDER]])
        hx = _nanmean([x[i, RB_HIP], x[i, LB_HIP]])
        hy = _nanmean([y[i, RB_HIP], y[i, LB_HIP]])
        if not any(np.isnan([sx, sy, hx, hy])):
            sh_dist[i] = np.sqrt((sx-hx)**2 + (sy-hy)**2) / bw[i]
    sh_dist = np.nan_to_num(sh_dist, nan=np.nanmedian(sh_dist[~np.isnan(sh_dist)]) if np.any(~np.isnan(sh_dist)) else 0.5)

    features = np.stack([
        speed,
        smoothed_speed,
        aspect,
        paw_head,
        tail_angle,
        spine_len,
        front_spread,
        back_spread,
        sh_dist,
    ], axis=1)

    feature_names = [
        "speed", "smoothed_speed", "aspect", "paw_head_norm",
        "tail_angle", "spine_len_norm", "front_paw_spread",
        "back_paw_spread", "shoulder_hip_dist"
    ]

    return features, feature_names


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
    labels_file.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_file, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["source", "frame"] + ["speed","smoothed_speed","aspect",
                "paw_head_norm","tail_angle","spine_len_norm",
                "front_paw_spread","back_paw_spread","shoulder_hip_dist","label"])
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
    from sklearn.model_selection import cross_val_score
    labels_file = Path(labels_file)
    model_file = Path(model_file)

    if not labels_file.exists():
        print(f"No labels found: {labels_file}")
        return

    # Load labels
    rows = []
    with open(labels_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    feat_cols = ["speed","smoothed_speed","aspect","paw_head_norm",
                 "tail_angle","spine_len_norm","front_paw_spread",
                 "back_paw_spread","shoulder_hip_dist"]

    X = np.array([[float(r[c]) for c in feat_cols] for r in rows])
    y = np.array([r["label"] for r in rows])

    print(f"\nTraining on {len(X)} labeled frames")
    print("Class distribution:", Counter(y))

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced"
    )

    if len(X) >= 10:
        scores = cross_val_score(clf, X, y, cv=min(5, len(X)//3), scoring="accuracy")
        print(f"Cross-val accuracy: {scores.mean():.2f} ± {scores.std():.2f}")

    clf.fit(X, y)

    # Feature importances
    feat_imp = sorted(zip(feat_cols, clf.feature_importances_), key=lambda x: -x[1])
    print("\nFeature importances:")
    for name, imp in feat_imp:
        print(f"  {name:25s}: {imp:.3f}")

    model_file.parent.mkdir(parents=True, exist_ok=True)
    with open(model_file, "wb") as f:
        pickle.dump(clf, f)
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
        clf = pickle.load(f)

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
