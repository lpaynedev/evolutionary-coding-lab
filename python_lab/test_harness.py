import json
import unittest
from pathlib import Path
from unittest.mock import patch

from python_lab.harness import probe_word_count, run_task

PIN = json.loads((Path(__file__).parents[1] / "driver" / "benchmark_pin.json").read_text())
DETECT = """def detect(reference, cases):
    center = sum([row[0] for row in reference]) / len(reference)
    return [abs(row[0] - center) > 8 for row in cases]
"""
COUNT = """def count_words(text):
    counts = {}
    word = ""
    for char in text + " ":
        if char in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
            word = word + char.lower()
        elif word:
            counts[word] = counts.get(word, 0) + 1
            word = ""
    return counts
"""


class HarnessTests(unittest.TestCase):
    def check_task(self, name, program, filename):
        supplied = []

        def fake(url, request):
            self.assertEqual(url, "http://127.0.0.1:11434/api/generate")
            prompt = json.loads(request["prompt"])
            self.assertEqual(prompt["filename"], filename)
            self.assertNotIn("holdout", prompt)
            supplied.append(prompt)
            head, tail = program.split("\n", 1)
            source = f"{head}\n    trial_marker = {len(supplied)}\n{tail}"
            return json.dumps({"model": PIN["model"], "done": True, "done_reason": "stop",
                               "response": json.dumps({"filename": filename, "source": source})}).encode()

        result = run_task(name, fake, lambda: PIN)
        self.assertEqual(result["model_requests"], 8)
        self.assertEqual(result["winner"]["id"], 1)
        self.assertEqual(len(result["generations"]), 3)
        self.assertEqual(supplied[4]["parent_source"], result["winner"]["source"])
        self.assertIsNotNone(result["final_score"])
        return result

    def test_anomaly_end_to_end_with_fake_transport(self):
        self.check_task("anomaly", DETECT, "detector.py")

    def test_words_end_to_end_with_fake_transport(self):
        self.assertEqual(self.check_task("word-count", COUNT, "word_count.py")["final_score"], 1.0)

    def test_single_probe_scores_visible_only_and_returns_admitted_source(self):
        from fixture.word_count.evaluator import grade
        calls = []

        def fake(url, request):
            calls.append(request)
            return json.dumps({"model": PIN["model"], "done": True, "done_reason": "stop",
                               "response": json.dumps({"filename": "word_count.py", "source": COUNT})}).encode()

        with patch.object(grade, "read_split", wraps=grade.read_split) as split:
            result = probe_word_count(fake, lambda: PIN)
        self.assertEqual([call.args[0] for call in split.call_args_list], ["visible"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["source"], COUNT)
        self.assertEqual(result["visible"]["passed"], result["visible"]["total"])
        self.assertFalse(result["holdoutUsed"])

    def test_rejected_founder_can_be_revised_inside_word_count_budget(self):
        from python_candidates import WORD_COUNT_CALLS
        from fixture.word_count.evaluator import grade
        messages = []
        invalid = 'def count_words(text):\n    return text.replace("a", "b")\n'

        def fake(url, request):
            prompt = json.loads(request["prompt"])
            messages.append(prompt)
            system = request["system"]
            self.assertIn(", ".join(WORD_COUNT_CALLS), system)
            for unrelated in ("str.split", "str.strip", "sorted", "zip", "abs"):
                self.assertNotIn(unrelated, system)
            self.assertNotIn("trial_marker", prompt["goal"])
            source = invalid if len(messages) <= 4 else COUNT
            return json.dumps({"model": PIN["model"], "done": True, "done_reason": "stop",
                               "response": json.dumps({"filename": "word_count.py", "source": source})}).encode()

        with patch.object(grade, "read_split", wraps=grade.read_split) as split:
            result = run_task("word-count", fake, lambda: PIN)
        self.assertEqual([call.args[0] for call in split.call_args_list], ["visible", "holdout"])
        self.assertEqual(len(messages), 8)
        self.assertEqual(result["attempts"][0]["rejection"], "only predefined calls are supported: replace at line 2")
        self.assertIsNone(result["attempts"][0]["visible"])
        self.assertEqual(messages[4]["parent_source"], invalid)
        self.assertEqual(messages[4]["rejection"], result["attempts"][0]["rejection"])
        self.assertIsNone(messages[4]["visible"])
        self.assertEqual((result["winner"]["id"], result["winner"]["parent"], result["final_score"]), (5, 1, 1.0))

    def test_documented_examples_using_actual_interpreter_and_scorer(self):
        import re
        from fixture.word_count.evaluator import grade
        from python_candidates import compile_candidate
        goal = Path(__file__).parents[1] / "fixture" / "word_count" / "public" / "goal.md"
        examples = re.findall(r'^- `(".*")` returns `(\{.*\})`\.$', goal.read_text(), re.MULTILINE)
        self.assertEqual(len(examples), 3)
        cases = [{"text": json.loads(text), "expected": json.loads(answer)} for text, answer in examples]
        candidate = compile_candidate(COUNT, "count_words", ("text",))
        scored = grade.score(cases, [candidate.run(case["text"]) for case in cases])
        self.assertEqual(scored["passed"], 3)
        self.assertTrue(scored["accepted"])

    def test_pin_fail_never_touches_model_or_holdout(self):
        with patch("python_lab.harness.anomaly.read_split") as split:
            with self.assertRaisesRegex(ValueError, "digest"):
                run_task("anomaly", lambda *_: self.fail("unexpected request"),
                         lambda: dict(PIN, digest="wrong"))
            split.assert_not_called()


if __name__ == "__main__":
    unittest.main()
