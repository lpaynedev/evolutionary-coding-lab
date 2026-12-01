"""Replay the recorded candidates; does not call or simulate a model."""
from pathlib import Path

from fixture.word_count.evaluator import grade
from python_candidates import compile_candidate
from python_lab.harness import _grade_word_count
from python_lab.seeded_word_revision import EDGE


def main():
    root = Path(__file__).resolve().parent
    paths = (
        root / "python_lab/known_broken_word_count.txt",
        root / "example/word_count.py",
    )
    for path in paths:
        candidate = compile_candidate(path.read_text(encoding="utf-8"), "count_words", ("text",))
        for name, cases in (
            ("practice", [*grade.read_split("visible"), EDGE]),
            ("held-out", grade.read_split("holdout")),
        ):
            result = _grade_word_count(candidate, cases, explain=False)
            print(f"{path.name} | {name}: {result['passed']}/{result['total']}")


if __name__ == "__main__":
    main()
