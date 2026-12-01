"""Connect the Python pilot to its two trusted fixtures and an injected proposer."""
from pathlib import Path

from driver.benchmark_pin import verify_local_baseline
from fixture.evaluator import grade as anomaly
from fixture.word_count.evaluator import grade as words
from model_proposals.adapter import ProposalAdapter, ProposalError, ProposalInput, VisibleResult
from python_candidates import CandidateError, compile_candidate
from python_lab import CandidateRejected, Rejection, Score, run

ROOT = Path(__file__).resolve().parents[1] / "fixture"
SUBSET = (
    "Return exactly one unannotated function with the starter name and parameters. "
    "No imports, classes, extra functions, or external resources. Use assignments, "
    "if, bounded for loops, list comprehensions and dictionaries. You may use abs, len, "
    "min, max, range, sorted, sum, indexing, and string lower/split/strip and dict.get. "
    "Use reassignment or indexing for accumulation; no += or list append."
)
TASKS = {
    "anomaly": (ROOT, "detector.py", "detect", ("reference", "cases")),
    "word-count": (ROOT / "word_count", "word_count.py", "count_words", ("text",)),
}


def _grade_word_count(candidate, cases, *, explain):
    predictions = [candidate.run(case["text"]) for case in cases]
    return words.score(cases, predictions, include_feedback=explain)


def probe_word_count(transport, inventory) -> dict:
    """Request one founder and score it through the same visible evaluator as the loop."""
    folder, filename, name, params = TASKS["word-count"]
    goal = (folder / "public" / "goal.md").read_text(encoding="utf-8")
    adapter = ProposalAdapter(transport, inventory, budget=1)
    try:
        source = adapter.propose(ProposalInput(filename, goal, "def count_words(text):\n    pass\n")).source
    except ProposalError as error:
        return {"status": "rejected", "stage": "parser", "reason": str(error)[:180], "holdoutUsed": False}
    try:
        candidate = compile_candidate(source, name, params)
        result = _grade_word_count(candidate, words.read_split("visible"), explain=True)
    except (CandidateError, ValueError) as error:
        return {"status": "rejected", "stage": "interpreter", "reason": str(error)[:180], "holdoutUsed": False}
    return {"status": "scored", "source": source, "visible": result, "holdoutUsed": False}


def run_task(task: str, transport, inventory, *, checkpoint=None, guarded=False) -> dict:
    """Use callbacks for model I/O; no network operations are implemented here."""
    folder, filename, name, params = TASKS[task]
    goal = (folder / "public" / "goal.md").read_text(encoding="utf-8")
    if task == "anomaly":
        goal += "\n" + SUBSET
    starter = f"def {name}({', '.join(params)}):\n    pass\n"
    verify_local_baseline(inventory())
    adapter = ProposalAdapter(transport, inventory, budget=8)
    fixture = anomaly if task == "anomaly" else words
    practice = fixture.read_split("visible")

    def propose(parent, feedback):
        previous = VisibleResult(feedback.value, feedback.feedback) if isinstance(feedback, Score) else None
        rejected = feedback.reason if isinstance(feedback, Rejection) else None
        try:
            return adapter.propose(ProposalInput(filename, goal, starter, previous, parent, rejected)).source
        except ProposalError as error:
            raise CandidateRejected(str(error)) from None

    def grade(source, data, explain):
        try:
            candidate = compile_candidate(source, name, params)
            if fixture is anomaly:
                found = candidate.run(data["reference"], data["cases"])
                result = anomaly.score(data["labels"], found)
                notes = [f"Missed anomalies: {result['false_negative']}",
                         f"False alarms: {result['false_positive']}"]
                metric = result["balanced_accuracy"]
            else:
                result = _grade_word_count(candidate, data, explain=explain)
                notes = [f"Exact visible cases passed: {result['passed']}/{result['total']}"]
                if explain:
                    notes.append(f"Wrong case indices: {result['incorrect_case_indices']}")
                metric = result["passed"] / result["total"]
            return Score(metric, tuple(notes) if explain else ())
        except (CandidateError, ValueError) as error:
            if not explain:
                raise CandidateRejected("the selected candidate did not satisfy the final evaluator") from None
            raise CandidateRejected(str(error)) from None

    result = run(propose, lambda src: grade(src, practice, True),
                 lambda src: grade(src, fixture.read_split("holdout"), False),
                 revise_rejections=task == "word-count", checkpoint=checkpoint, guarded=guarded,
                 require_revision_change=task == "word-count")
    result["task"] = task
    result["filename"] = filename
    result["model_requests"] = adapter.attempts_used
    return result
