"""Grade JSON word counts without loading or running candidate code."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
SPLITS = {
    "visible": ROOT / "public" / "visible.json",
    "holdout": ROOT / "evaluator" / "holdout.json",
}
WORD = re.compile(r"[a-z]+")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def _is_count_map(value: object) -> bool:
    return type(value) is dict and all(
        type(word) is str and WORD.fullmatch(word) and type(count) is int and count > 0
        for word, count in value.items()
    )


def read_split(name: str) -> list[dict]:
    data = load_json(SPLITS[name])
    if type(data) is not dict or set(data) != {"schema", "cases"} or type(data["schema"]) is not int or data["schema"] != 1:
        raise ValueError("unsupported fixture schema")
    cases = data["cases"]
    if type(cases) is not list or not cases:
        raise ValueError("fixture requires a nonempty case list")
    for case in cases:
        if (
            type(case) is not dict
            or set(case) != {"text", "expected"}
            or type(case["text"]) is not str
            or not _is_count_map(case["expected"])
        ):
            raise ValueError("malformed fixture case")
    return cases


def score(cases: list[dict], predictions: object, *, include_feedback: bool = False) -> dict:
    if type(predictions) is not list or len(predictions) != len(cases):
        raise ValueError(f"expected a JSON array of exactly {len(cases)} count maps")
    if not all(_is_count_map(prediction) for prediction in predictions):
        raise ValueError("expected lowercase ASCII word keys and positive integer counts")
    incorrect = [
        i for i, (case, prediction) in enumerate(zip(cases, predictions))
        if prediction != case["expected"]
    ]
    result = {
        "schema": 1,
        "passed": len(cases) - len(incorrect),
        "total": len(cases),
        "accepted": not incorrect,
    }
    if include_feedback:
        result["incorrect_case_indices"] = incorrect
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        cases = read_split(args.split)
        result = score(cases, load_json(args.predictions), include_feedback=args.split == "visible")
    except (OSError, ValueError) as error:
        parser.exit(2, f"invalid result: {error}\n")
    print(json.dumps({**result, "split": args.split}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
