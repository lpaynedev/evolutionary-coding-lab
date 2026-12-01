"""Grade JSON predictions; never import or execute a candidate module."""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
SPLITS = {
    "visible": ROOT / "public" / "visible.json",
    "holdout": ROOT / "evaluator" / "holdout.json",
}


def _validate_rows(rows: object, field: str) -> None:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{field} must be a nonempty list of rows")
    for row in rows:
        if not isinstance(row, list) or len(row) != 3 or any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in row
        ):
            raise ValueError(f"{field} requires rows of three finite numbers")


def read_split(name: str) -> dict:
    data = json.loads(SPLITS[name].read_text(encoding="utf-8"))
    if set(data) != {"schema", "reference", "cases", "labels"} or data["schema"] != 1:
        raise ValueError("unsupported fixture schema")
    _validate_rows(data["reference"], "reference")
    _validate_rows(data["cases"], "cases")
    score(data["labels"], data["labels"])
    if len(data["cases"]) != len(data["labels"]):
        raise ValueError("each case must have one label")
    return data


def score(labels: list[bool], predictions: object) -> dict:
    if type(labels) is not list or any(type(label) is not bool for label in labels):
        raise ValueError("labels must be a JSON boolean array")
    if type(predictions) is not list or len(predictions) != len(labels) or any(
        type(value) is not bool for value in predictions
    ):
        raise ValueError(f"expected a JSON array of exactly {len(labels)} booleans")
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("balanced accuracy requires both classes")
    tp = sum(a and p for a, p in zip(labels, predictions))
    tn = sum(not a and not p for a, p in zip(labels, predictions))
    metric = (Fraction(tp, positives) + Fraction(tn, negatives)) / 2
    return {
        "balanced_accuracy": float(metric),
        "balanced_accuracy_exact": str(metric),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": negatives - tn,
        "false_negative": positives - tp,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        data = read_split(args.split)
        predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
        result = {"schema": 1, "split": args.split, **score(data["labels"], predictions)}
        if args.split == "visible":
            result["incorrect_case_indices"] = [
                i for i, (label, guess) in enumerate(zip(data["labels"], predictions))
                if label != guess
            ]
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(2, f"invalid result: {error}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
