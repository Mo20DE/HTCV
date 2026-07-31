"""Regression checks for the SuperAnimal-Quadruped feature schema."""

import ast
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cat_behavior_estimation_pipeline import (
    BACK_LEFT_PAW,
    BACK_RIGHT_PAW,
    BODY_PART_NAMES,
    FEATURE_NAMES,
    FRONT_LEFT_PAW,
    FRONT_RIGHT_PAW,
    extract_features,
    load_json,
    predict,
)


PROJECT_DIR = Path(__file__).resolve().parent


class PipelineSchemaTests(unittest.TestCase):
    def test_official_paw_indices(self):
        self.assertEqual(BODY_PART_NAMES[0], "nose")
        self.assertEqual(FRONT_LEFT_PAW, 26)
        self.assertEqual(FRONT_RIGHT_PAW, 29)
        self.assertEqual(BACK_LEFT_PAW, 30)
        self.assertEqual(BACK_RIGHT_PAW, 35)

    def test_blender_pipeline_uses_the_same_schema(self):
        blender_script = (
            PROJECT_DIR.parent
            / "keypoints-to-blender-cat-rig"
            / "keypoints_to_blender_cat_rig_pipeline.py"
        )
        tree = ast.parse(blender_script.read_text(encoding="utf-8"))
        assignments = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"BODY_PART_NAMES", "MAPPING_SPECS"}
        }
        self.assertEqual(tuple(assignments["BODY_PART_NAMES"]), BODY_PART_NAMES)
        mapped_keypoints = {spec["keypoint"] for spec in assignments["MAPPING_SPECS"]}
        self.assertEqual(
            mapped_keypoints,
            {
                "kp_front_left_paw",
                "kp_front_right_paw",
                "kp_back_left_paw",
                "kp_back_right_paw",
            },
        )

    def test_all_supplied_clips_produce_finite_features(self):
        json_files = sorted((PROJECT_DIR / "train_data").glob("*.json"))
        json_files += sorted((PROJECT_DIR / "test_data").glob("*.json"))
        self.assertEqual(len(json_files), 6)

        for json_path in json_files:
            with self.subTest(json_path=json_path.name):
                x, y, confidence, frame_count = load_json(json_path)
                features, names = extract_features(x, y)
                self.assertEqual(x.shape, (frame_count, len(BODY_PART_NAMES)))
                self.assertEqual(confidence.shape, x.shape)
                self.assertEqual(features.shape, (frame_count, len(FEATURE_NAMES)))
                self.assertEqual(names, list(FEATURE_NAMES))
                self.assertTrue(np.all(np.isfinite(features)))

    def test_single_frame_feature_extraction_keeps_shape(self):
        source = PROJECT_DIR / "train_data" / "walking_train.json"
        x, y, _confidence, _frame_count = load_json(source)
        features, _names = extract_features(x[:1], y[:1])
        self.assertEqual(features.shape, (1, len(FEATURE_NAMES)))
        self.assertTrue(np.all(np.isfinite(features)))

    def test_invalid_top_level_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            invalid_path = Path(temp_dir) / "invalid.json"
            invalid_path.write_text('{"not": "a frame list"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-empty list"):
                load_json(invalid_path)

    def test_wrong_keypoint_count_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            invalid_path = Path(temp_dir) / "invalid.json"
            invalid_path.write_text(
                json.dumps([{"bodyparts": [[[0, 0, 1]]]}]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "has 1 keypoints"):
                load_json(invalid_path)

    def test_incompatible_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "incompatible.pkl"
            with open(model_path, "wb") as model_file:
                pickle.dump("incompatible-model-format", model_file)
            with self.assertRaisesRegex(ValueError, "Incompatible model"):
                predict(
                    PROJECT_DIR / "test_data" / "walking_test.json",
                    model_file=model_path,
                    output_dir=Path(temp_dir),
                    show_plot=False,
                )


if __name__ == "__main__":
    unittest.main()
