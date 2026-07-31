"""Build example labels, train a model, and classify all supplied test clips."""

import csv
from collections import Counter
from pathlib import Path

from cat_behavior_estimation_pipeline import extract_features, load_json, predict, train


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
LABELS_FILE = OUTPUT_DIR / "example_labels.csv"
MODEL_FILE = OUTPUT_DIR / "example_model.pkl"

TRAINING_CLIPS = {
    PROJECT_DIR / "train_data" / "walking_train.json": "Walking",
    PROJECT_DIR / "train_data" / "sitting_train.json": "Sitting",
    PROJECT_DIR / "train_data" / "resting_train.json": "Resting",
}

TEST_CLIPS = {
    PROJECT_DIR / "test_data" / "walking_test.json": "Walking",
    PROJECT_DIR / "test_data" / "sitting_test.json": "Sitting",
    PROJECT_DIR / "test_data" / "resting_test.json": "Resting",
}


def create_example_labels():
    """Create a labeled feature CSV from the three pre-separated training clips."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows_written = 0

    with open(LABELS_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        header_written = False

        for json_path, behavior in TRAINING_CLIPS.items():
            x, y, _confidence, frame_count = load_json(json_path)
            features, feature_names = extract_features(x, y)

            if not header_written:
                writer.writerow(["source", "frame", *feature_names, "label"])
                header_written = True

            for frame_index in range(frame_count):
                writer.writerow([json_path.name, frame_index, *features[frame_index], behavior])
                rows_written += 1

    print(f"Created {LABELS_FILE} with {rows_written} labeled frames")


def main():
    create_example_labels()
    train(labels_file=LABELS_FILE, model_file=MODEL_FILE)

    print("\nIndependent test clips:")
    for json_path, expected_behavior in TEST_CLIPS.items():
        predictions, probabilities = predict(
            json_path,
            model_file=MODEL_FILE,
            output_dir=OUTPUT_DIR,
            show_plot=False,
        )
        correct = sum(prediction == expected_behavior for prediction in predictions)
        print(
            f"  {json_path.name}: expected={expected_behavior}, "
            f"correct={correct}/{len(predictions)}, "
            f"predictions={dict(Counter(predictions))}, "
            f"probability_shape={probabilities.shape}"
        )


if __name__ == "__main__":
    main()
