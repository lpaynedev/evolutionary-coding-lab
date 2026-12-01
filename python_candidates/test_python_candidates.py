import json
from pathlib import Path
import unittest

from python_candidates import CandidateError, compile_candidate, evaluate_cases


DETECT = """def detect(reference, cases):
    mean = [sum(row[i] for row in reference) / len(reference) for i in range(3)]
    return [sum(abs(row[i] - mean[i]) for i in range(3)) > 8 for row in cases]
"""

WORDS = """def count_words(text):
    counts = {}
    word = ""
    for ch in text + " ":
        if "a" <= ch <= "z" or "A" <= ch <= "Z":
            word = word + ch.lower()
        elif word:
            counts[word] = counts.get(word, 0) + 1
            word = ""
    return counts
"""


class CandidateTests(unittest.TestCase):
    def test_anomaly_numeric_comprehensions(self):
        c = compile_candidate(DETECT, "detect", ("reference", "cases"))
        self.assertEqual(c.run([[0, 0, 0], [1, 1, 1]], [[1, 1, 1], [12, -1, 0]]), [False, True])
        self.assertEqual(c.run([[1, 1, 1]], []), [])
        visible_path = Path(__file__).resolve().parent.parent / "fixture/public/visible.json"
        if visible_path.exists():
            visible = json.loads(visible_path.read_text())
            rows = visible["cases"]
            predictions = c.run(visible["reference"], rows)
            self.assertEqual(len(predictions), len(rows))
            self.assertTrue(all(type(x) is bool for x in predictions))

    def test_word_count_ascii_only(self):
        c = compile_candidate(WORDS, "count_words", ("text",))
        cases = [["Cat-cat, DOG!"], ["éAKZ42zZ—don't"], ["123?!"], [""]]
        expected = [{"cat": 2, "dog": 1}, {"a": 1, "z": 1, "zz": 1, "don": 1, "t": 1}, {}, {}]
        self.assertEqual(evaluate_cases(c, cases), [{"ok": True, "value": x} for x in expected])
        visible_path = Path(__file__).resolve().parent.parent / "fixture/word_count/public/visible.json"
        if visible_path.exists():
            for item in json.loads(visible_path.read_text())["cases"]:
                self.assertEqual(c.run(item["text"]), item["expected"])

    def test_reject_disallowed_syntax_even_in_dead_branches(self):
        for statement in [
            "import math", "while False: return 1", "return object()", "return text.__class__",
            "return text.lower", "return (lambda: 1)()", "return open(text)", "return 2**4",
            "return text[1:2]", "return [y for x in [] for y in x]",
            "sum = 2", "return max([1], default=0)", "return {**{}}",
        ]:
            with self.subTest(statement=statement), self.assertRaises(CandidateError):
                compile_candidate(f"def count_words(text):\n    if False:\n        {statement}\n    return {{}}", "count_words", ("text",))
        for source in ["", "@x\ndef count_words(text):\n    return {}", "def count_words(text=None):\n    return {}",
                       "def count_words(text: str):\n    return {}", WORDS + "\nx = 1\n"]:
            with self.assertRaises(CandidateError):
                compile_candidate(source, "count_words", ("text",))

    def test_reject_resource_expansion(self):
        for body, expected in [
            ("return range(999999)", "sequence length"),
            ("return 999999999 * 999999999", "numeric limit"),
            ("return text + text", "text length"),
            ("for i in range(256):\n        for j in range(256):\n            x = i + j\n    return x", "step budget"),
        ]:
            with self.subTest(body=body):
                c = compile_candidate(f"def count_words(text):\n    {body}", "count_words", ("text",))
                with self.assertRaisesRegex(CandidateError, expected):
                    c.run("a" * 3_000)
        c = compile_candidate(WORDS, "count_words", ("text",))
        with self.assertRaisesRegex(CandidateError, "text length"):
            c.run("a" * 5_000)
        with self.assertRaisesRegex(CandidateError, "source size"):
            compile_candidate(WORDS + "#" * 8_000, "count_words", ("text",))

    def test_data_is_copied_and_wrong_operations_are_contained(self):
        c = compile_candidate('def sample(counts):\n    counts["x"] = counts.get("x", 0) + 1\n    return counts', "sample", ("counts",))
        value = {"x": 1}
        self.assertEqual(c.run(value), {"x": 2})
        self.assertEqual(c.run(value), {"x": 2})
        self.assertEqual(value, {"x": 1})
        results = evaluate_cases(c, [[{}], [None], []])
        self.assertEqual([x["ok"] for x in results], [True, False, False])
        self.assertTrue(all("None" not in x["error"] for x in results[1:]))
        with self.assertRaisesRegex(CandidateError, "unsupported scalar"):
            c.run(object())
        for expression in ['range(1, 2, 0)', 'min([])', 'text.split("")']:
            bad = compile_candidate(f"def sample(text):\n    return {expression}", "sample", ("text",))
            self.assertEqual(evaluate_cases(bad, [["a"]]), [{"ok": False, "error": "invalid operation: ValueError"}])
        with self.assertRaisesRegex(CandidateError, "bounded sequence"):
            evaluate_cases(c, [[{}]] * 65)
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(CandidateError, "depth limit"):
            c.run(cyclic)


if __name__ == "__main__":
    unittest.main()
