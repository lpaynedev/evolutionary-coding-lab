"""Small model-agnostic generation loop for Python-first lab staging."""
import ast
from dataclasses import dataclass
from difflib import unified_diff
from hashlib import sha256
import math
from typing import Callable


@dataclass(frozen=True)
class Score:
    value: float
    feedback: tuple[str, ...] = ()


@dataclass(frozen=True)
class Rejection:
    reason: str


class CandidateRejected(ValueError):
    """Expected candidate or proposal rejection; consumes the attempt."""


def _score(value: Score) -> Score:
    if (not isinstance(value, Score) or type(value.value) not in (int, float)
            or not math.isfinite(value.value) or not 0 <= value.value <= 1
            or len(value.feedback) > 8
            or any(not isinstance(x, str) or len(x) > 240 for x in value.feedback)):
        raise ValueError("invalid internal scorer response")
    return value


def _control_flow(fn):
    """Compare statement structure, ignoring spelling, literals and unreachable tails."""
    def block(statements):
        steps = []
        for stmt in statements:
            if isinstance(stmt, ast.Return):
                steps.append(("return",))
                break
            if isinstance(stmt, ast.If):
                if isinstance(stmt.test, ast.Constant):
                    branch = stmt.body if stmt.test.value else stmt.orelse
                    resolved = block(branch)
                    steps.extend(resolved)
                    if resolved and resolved[-1] == ("return",):
                        break
                else:
                    yes, no = block(stmt.body), block(stmt.orelse)
                    if yes or no:
                        steps.append(("if", yes, no))
            elif isinstance(stmt, ast.For):
                steps.append(("for", block(stmt.body)))
            elif isinstance(stmt, ast.Assign) and any(isinstance(target, ast.Subscript)
                                                     for target in stmt.targets):
                steps.append(("indexed-write",))
        return tuple(steps)
    return block(fn.body) if isinstance(fn, ast.FunctionDef) else ()


def run(
    propose: Callable[[str | None, Score | Rejection | None], str],
    visible: Callable[[str], Score],
    final: Callable[[str], Score],
    *,
    revise_rejections: bool = False,
    checkpoint: Callable[[dict], None] | None = None,
    guarded: bool = False,
    require_revision_change: bool = False,
) -> dict:
    """Score four founders, then explore two children in each of two rounds."""
    attempts = []
    rounds = []
    survivors = []
    fingerprints = set()

    def attempt(generation: int, parent: dict | None = None) -> dict:
        candidate = {"id": len(attempts) + 1, "generation": generation,
                     "parent": parent["id"] if parent else None,
                     "source": None, "visible": None, "diff": None, "rejection": None}
        attempts.append(candidate)
        try:
            feedback = None
            if parent is not None:
                feedback = parent["visible"] or Rejection(parent["rejection"])
            source = propose(parent["source"] if parent else None, feedback)
            if not isinstance(source, str) or not source.strip() or len(source) > 6000:
                raise CandidateRejected("proposal must be one nonempty Python source within the size limit")
            try:
                tree = ast.parse(source)
                canonical = ast.dump(tree, include_attributes=False)
            except (SyntaxError, ValueError) as error:
                raise CandidateRejected("proposal is not valid Python") from error
            fingerprint = sha256(canonical.encode()).hexdigest()
            if fingerprint in fingerprints:
                raise CandidateRejected("duplicate source")
            fingerprints.add(fingerprint)
            candidate["source"] = source
            if parent is not None:
                candidate["diff"] = "\n".join(unified_diff(
                    parent["source"].splitlines(), source.splitlines(),
                    fromfile=f"candidate-{parent['id']}", tofile=f"candidate-{candidate['id']}",
                    lineterm=""))
            if parent is not None and require_revision_change:
                parent_shape = _control_flow(ast.parse(parent["source"]).body[0])
                if _control_flow(tree.body[0]) == parent_shape:
                    raise CandidateRejected("revision does not change the parent's control-flow structure")
            candidate["visible"] = _score(visible(source))
        except CandidateRejected as error:
            candidate["rejection"] = str(error)[:240]
        if checkpoint is not None:
            current = candidate["visible"]
            checkpoint({**candidate, "visible": {"score": current.value, "feedback": list(current.feedback)}
                        if current is not None else None})
        return candidate

    for generation in range(1, 4):
        repairable = [c for c in attempts if revise_rejections
                      and c["generation"] == generation - 1
                      and c["source"] is not None and c["rejection"] is not None]
        parents = (None,) * 4 if generation == 1 else tuple(
            (survivors + repairable + [None, None])[:2])
        new = [attempt(generation, parent) for parent in parents]
        pool = [c for c in [*survivors, *new] if c["visible"] is not None]
        survivors = sorted(pool, key=lambda c: c["visible"].value, reverse=True)[:2]
        rounds.append({"generation": generation, "proposed": [c["id"] for c in new],
                       "retained": [c["id"] for c in survivors],
                       "selection_rule": "top two visible scores; incumbents win ties"})
        if guarded and not survivors and not any(c["source"] is not None for c in new):
            raise RuntimeError("No viable candidate or repairable source after a generation")
    winner = survivors[0] if survivors else None
    final_score = None
    final_rejection = None
    if winner is not None:
        try:
            final_score = _score(final(winner["source"])).value
        except CandidateRejected as error:
            final_rejection = str(error)[:240]
    for candidate in attempts:
        if candidate["visible"] is not None:
            s = candidate["visible"]
            candidate["visible"] = {"score": s.value, "feedback": list(s.feedback)}
    return {"attempts": attempts, "generations": rounds, "winner": winner,
            "final_score": final_score, "final_rejection": final_rejection}
