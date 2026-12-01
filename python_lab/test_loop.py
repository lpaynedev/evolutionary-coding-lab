import unittest

from python_lab import CandidateRejected, Score, run


class PilotTests(unittest.TestCase):
    def test_lineage_budget_and_holdout_order(self):
        events = []

        def propose(parent, feedback):
            if parent is not None:
                self.assertEqual(feedback.feedback, ("visible feedback",))
            events.append("propose")
            return f"def f(x): return {len(events)}\n"

        def grade(source):
            events.append("visible")
            return Score(int(source.split()[-1]) / 20, ("visible feedback",))

        def final(source):
            events.append("final")
            return Score(0.5, ("should never be in report",))

        data = run(propose, grade, final)
        self.assertEqual(events, ["propose", "visible"] * 8 + ["final"])
        self.assertEqual(data["winner"]["generation"], 3)
        self.assertIsNotNone(data["winner"]["parent"])
        self.assertIn("candidate-", data["winner"]["diff"])
        self.assertEqual(data["final_score"], 0.5)
        self.assertNotIn("should never be in report", str(data))

    def test_duplicates_and_expected_errors_consume_budget(self):
        sources = iter(("good", "# formatting only\ngood", "rejected", "also", "d", "e", "f", "g"))

        def grade(source):
            if source == "rejected":
                raise CandidateRejected("syntax outside the subset")
            return Score(0)

        data = run(lambda *_: next(sources), grade, lambda _: Score(0.25))
        self.assertEqual(len(data["attempts"]), 8)
        self.assertEqual(data["attempts"][1]["rejection"], "duplicate source")
        self.assertEqual(data["attempts"][2]["rejection"], "syntax outside the subset")
        self.assertEqual(data["winner"]["source"], "good")

    def test_no_valid_candidate_does_not_read_final(self):
        def reject(_):
            raise CandidateRejected("unsupported")
        data = run(lambda *_: "reject_me", reject, lambda _: self.fail("final data read"))
        self.assertIsNone(data["winner"])
        self.assertIsNone(data["final_score"])
        self.assertEqual(len(data["attempts"]), 8)


if __name__ == "__main__":
    unittest.main()
