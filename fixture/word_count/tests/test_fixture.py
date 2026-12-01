import json
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluator"))
import grade


class WordCountFixture(unittest.TestCase):
    def test_cases_agree_with_spec_and_splits_do_not_overlap(self):
        visible, holdout = (grade.read_split(split) for split in ("visible", "holdout"))
        self.assertFalse(
            {case["text"] for case in visible} & {case["text"] for case in holdout}
        )
        self.assertFalse((ROOT / "public" / "holdout.json").exists())
        for case in visible + holdout:
            oracle = dict(Counter(word.lower() for word in re.findall(r"[a-zA-Z]+", case["text"])))
            with self.subTest(text=case["text"]):
                self.assertEqual(case["expected"], oracle)

    def test_score_exact_values_and_keys_but_ignore_order(self):
        cases = [{"text": "A b B", "expected": {"a": 1, "b": 2}}]
        self.assertTrue(grade.score(cases, [{"b": 2, "a": 1}])["accepted"])
        for prediction in ({"a": 1}, {"b": 1, "a": 1}, {"b": 2, "a": 1, "c": 1}):
            with self.subTest(prediction=prediction):
                result = grade.score(cases, [prediction], include_feedback=True)
                self.assertEqual(result["passed"], 0)
                self.assertFalse(result["accepted"])
                self.assertEqual(result["incorrect_case_indices"], [0])

    def test_reject_malformed_predictions(self):
        cases = [{"text": "a", "expected": {"a": 1}}]
        for invalid in ([], [{}, {}], [1], [{"A": 1}], [{"a-b": 1}], [{"a": True}], [{"a": 1.0}], [{"a": 0}], [{"a": -1}], [{"α": 1}]):
            with self.subTest(prediction=invalid), self.assertRaises(ValueError):
                grade.score(cases, invalid)

    def test_cli_hides_final_per_case_feedback(self):
        with tempfile.TemporaryDirectory() as temporary:
            pred = Path(temporary) / "predictions.json"
            for split in ("visible", "holdout"):
                cases = grade.read_split(split)
                pred.write_text(json.dumps([{}] * len(cases)), encoding="utf-8")
                output = self._grade_cli(split, pred, temporary, check=True)
                result = json.loads(output.stdout)
                self.assertFalse(result["accepted"])
                self.assertEqual(result["total"], len(cases))
                self.assertEqual(result["split"], split)
                self.assertEqual("incorrect_case_indices" in result, split == "visible")
                self.assertNotIn("expected", result)
            pred.write_text('[{"a": 1, "a": 2}]', encoding="utf-8")
            output = self._grade_cli("visible", pred, temporary)
            self.assertEqual(output.returncode, 2)
            self.assertIn("duplicate JSON object key", output.stderr)

    @staticmethod
    def _grade_cli(split, pred, cwd, *, check=False):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "evaluator" / "grade.py"),
             "--split", split, "--predictions", str(pred)],
            text=True, capture_output=True, cwd=cwd, check=check,
        )


if __name__ == "__main__":
    unittest.main()
