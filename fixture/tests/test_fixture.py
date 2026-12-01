import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluator"))
import grade


def trusted_smoke_detector(reference, cases):
    """A simple feasibility check for fixture maintainers, not a benchmark arm."""
    columns = list(zip(*reference))
    centers = [statistics.mean(col) for col in columns]
    deviations = [statistics.stdev(col) for col in columns]
    slope = statistics.covariance(*columns[:2]) / statistics.variance(columns[0])
    line_delta = [y - centers[1] - slope * (x - centers[0]) for x, y, _ in reference]
    tolerance = max(4.0, 2.5 * statistics.stdev(line_delta))
    return [
        any(abs(value - center) > 2.7 * deviation for value, center, deviation
            in zip(row, centers, deviations))
        or abs(row[1] - centers[1] - slope * (row[0] - centers[0])) > tolerance
        for row in cases
    ]


class FixtureTests(unittest.TestCase):
    def test_independent_batches_and_both_classes(self):
        visible = grade.read_split("visible")
        holdout = grade.read_split("holdout")
        visible_rows = set(map(tuple, visible["reference"] + visible["cases"]))
        holdout_rows = set(map(tuple, holdout["reference"] + holdout["cases"]))
        self.assertFalse(visible_rows & holdout_rows)
        self.assertNotEqual(visible["reference"], holdout["reference"])
        self.assertNotEqual(sum(holdout["labels"]), len(holdout["labels"])/2)
        self.assertFalse((ROOT / "public" / "holdout.json").exists())

    def test_balanced_accuracy_uses_equal_class_weight(self):
        labels = [True, True, False, False, False, False]
        result = grade.score(labels, [True, False, False, False, False, True])
        self.assertEqual(result["balanced_accuracy_exact"], "5/8")
        self.assertEqual(result["balanced_accuracy"], 0.625)
        self.assertEqual(
            [result[k] for k in ("true_positive", "true_negative", "false_positive", "false_negative")],
            [1, 3, 1, 1],
        )
        self.assertEqual(grade.score(labels, [False] * len(labels))["balanced_accuracy"], 0.5)

    def test_rejects_missing_extra_and_non_boolean_predictions(self):
        for wrong in ([False], [True, False, False], [1, 0], [[True], False], {"0": True}):
            with self.subTest(predictions=wrong), self.assertRaises(ValueError):
                grade.score([True, False], wrong)

    def test_smoke_detector_eschews_constant_trivial_strategy(self):
        for name in ("visible", "holdout"):
            with self.subTest(split=name):
                data = grade.read_split(name)
                prediction = trusted_smoke_detector(data["reference"], data["cases"])
                self.assertGreaterEqual(grade.score(data["labels"], prediction)["balanced_accuracy"], .8)

    def test_grader_cli_reports_feedback_only_for_visible(self):
        with tempfile.TemporaryDirectory() as work:
            prediction_file = Path(work) / "predictions.json"
            for split in ("visible", "holdout"):
                data = grade.read_split(split)
                prediction_file.write_text(json.dumps([False] * len(data["labels"])), encoding="utf-8")
                out = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "evaluator" / "grade.py"),
                     "--split", split, "--predictions", str(prediction_file)],
                    text=True, capture_output=True, check=True, cwd=work,
                )
                result = json.loads(out.stdout)
                self.assertEqual(result["split"], split)
                self.assertEqual(result["balanced_accuracy_exact"], "1/2")
                self.assertEqual("incorrect_case_indices" in result, split == "visible")
                self.assertNotIn("labels", result)
            prediction_file.write_text("[0]", encoding="utf-8")
            out = subprocess.run(
                [sys.executable, "-B", str(ROOT / "evaluator" / "grade.py"),
                 "--split", "visible", "--predictions", str(prediction_file)],
                text=True, capture_output=True,
            )
            self.assertEqual(out.returncode, 2)
            self.assertIn("invalid result", out.stderr)


if __name__ == "__main__":
    unittest.main()
