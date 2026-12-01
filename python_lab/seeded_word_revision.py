"""Separately labeled public edge-case challenge for the preserved winner."""

import ast
from difflib import unified_diff
from hashlib import sha256
import json

from fixture.word_count.evaluator import grade
from model_proposals.adapter import ProposalAdapter, ProposalError, ProposalInput, VisibleResult
from python_candidates import CandidateError, compile_candidate
from python_lab import _control_flow
from python_lab.harness import _grade_word_count, TASKS

PARENT_SHA = "b996d0a8501f3707bfb8b5676e4d97320c8875a36cf6291cb658e8f758c2ef10"
STARTER = "def count_words(text):\n    pass\n"
EDGE = {"text": "A\u212aB", "expected": {"a": 1, "b": 1}}


def challenge(parent, dispatch, inventory, save_parent, checkpoint, *, limit=8):
    """Score the known parent, then use at most the existing eight revision slots."""
    if sha256(parent.encode()).hexdigest() != PARENT_SHA:
        raise RuntimeError("Seed parent identity changed")
    if type(limit) is not int or not 1 <= limit <= 8:
        raise RuntimeError("Invalid seeded revision limit")
    cases = [*grade.read_split("visible"), EDGE]
    folder, filename, name, params = TASKS["word-count"]
    goal = (folder / "public" / "goal.md").read_text(encoding="utf-8")
    model_parent = compile_candidate(parent, name, params)
    baseline = _grade_word_count(model_parent, cases, explain=True)
    observed = model_parent.run(EDGE["text"])
    if baseline["incorrect_case_indices"] != [len(cases) - 1] or observed != {"akb": 1}:
        raise RuntimeError("Seeded visible failure changed")
    save_parent({"source": parent, "sourceSHA256": PARENT_SHA, "visible": baseline,
                 "addedPublicCase": EDGE, "observed": observed, "holdoutUsed": False})
    score = baseline["passed"] / baseline["total"]
    evidence = json.dumps({"input": EDGE["text"], "expected": EDGE["expected"],
                           "actual": observed}, ensure_ascii=True, sort_keys=True)
    feedback = [f"Parent passed {baseline['passed']}/{baseline['total']} public cases. Failing case: {evidence}",
                "Determine whether the original character is an ASCII letter before case normalization. "
                "A non-ASCII character separates words even if lowercasing would produce an ASCII letter."]
    adapter = ProposalAdapter(dispatch, inventory, budget=limit)
    seen = {ast.dump(ast.parse(parent), include_attributes=False)}
    parent_shape = _control_flow(ast.parse(parent).body[0])
    attempts = []
    winner = None
    for ordinal in range(1, limit + 1):
        record = {"id": ordinal, "parent": "preserved-founder-1", "visible": None,
                  "source": None, "diff": None, "astDistinct": None, "rejection": None}
        try:
            proposal = adapter.propose(ProposalInput(filename, goal, STARTER,
                                      VisibleResult(score, tuple(feedback)), parent))
            child = proposal.source
            tree = ast.parse(child)
            identity = ast.dump(tree, include_attributes=False)
            record["astDistinct"] = identity not in seen
            if not record["astDistinct"]:
                record["diff"] = ""
                raise CandidateError("duplicate source")
            seen.add(identity)
            record["diff"] = "\n".join(unified_diff(parent.splitlines(), child.splitlines(),
                                      "preserved-founder-1", f"revision-{ordinal}", lineterm=""))
            candidate = compile_candidate(child, name, params)
            visible = _grade_word_count(candidate, cases, explain=True)
            changed = _control_flow(tree.body[0]) != parent_shape
            record.update(source=child, visible=visible, controlFlowChanged=changed,
                          deltaPassed=visible["passed"] - baseline["passed"])
            if not changed and visible["passed"] <= baseline["passed"]:
                raise CandidateError("revision has no control-flow change or visible improvement")
        except (ProposalError, CandidateError, ValueError) as err:
            record["rejection"] = str(err)[:240]
            feedback[2:] = [f"Last revision rejected: {record['rejection']}"]
        checkpoint(record)
        attempts.append(record)
        if record["rejection"] is None and record["visible"] and record["visible"]["accepted"]:
            winner = record
            break
    return {"task": "word-count", "challenge": "seeded public ASCII edge case",
            "parentVisible": baseline, "holdoutUsed": False, "model_requests": adapter.attempts_used,
            "attempts": attempts, "winner": winner, "final_score": None}
