import ast
from difflib import unified_diff
import json
from pathlib import Path
from time import monotonic

from fixture.word_count.evaluator import grade
from model_proposals.adapter import ProposalAdapter, ProposalError, ProposalInput, VisibleResult
from python_candidates import CandidateError, compile_candidate
from python_lab.harness import _grade_word_count, TASKS
from python_lab.local_ollama import generate, inventory
from python_lab.seeded_word_revision import EDGE

filename = "word_count.py"
base = (TASKS["word-count"][0] / "public" / "goal.md").read_text()
starter = "def count_words(text):\n    pass\n"
practice = [*grade.read_split("visible"), EDGE]
adapter = ProposalAdapter(generate, inventory, budget=4)
rows = []
seen = {}

def attempt(label, goal, parent=None, feedback=None):
    t = monotonic()
    row = {"id":label, "parent": parent["id"] if parent else None}
    try:
        src = adapter.propose(ProposalInput(filename,goal,starter,feedback,parent["source"] if parent else None)).source
        key = ast.dump(ast.parse(src), include_attributes=False)
        row["source"] = src
        if key in seen:
            row["duplicate_of"] = seen[key]
        else:
            seen[key] = label
            candidate = compile_candidate(src,"count_words",("text",))
            row["practice"] = _grade_word_count(candidate,practice,explain=True)
    except (ProposalError, CandidateError, ValueError) as exc:
        row["rejected"] = str(exc)
    row["seconds"] = round(monotonic()-t,1)
    rows.append(row)
    print(json.dumps({k:v for k,v in row.items() if k!="source"}),flush=True)
    return row

attempt("A",base+"\nImplementation preference: make a second string by replacing separators with a space, then split and count.")
attempt("B",base+"\nImplementation preference: scan one character at a time, accumulating each word and flushing it at a separator or the end.")
scored=[r for r in rows if "practice" in r]
repairable=[r for r in scored if r["practice"]["incorrect_case_indices"]]
parent=max(repairable,key=lambda r:r["practice"]["passed"],default=None)
for id in ("C","D") if parent else ():
    s=parent["practice"]
    notes=[f"Parent scored {s['passed']}/{s['total']} on visible cases."]
    for ix in s["incorrect_case_indices"][:3]:
        case=practice[ix]
        output=compile_candidate(parent["source"],"count_words",("text",)).run(case["text"])
        notes.append(json.dumps({"input":case["text"],"expected":case["expected"],"actual":output},ensure_ascii=True)[:270])
    child=attempt(id,base+"\nRevise your parent to address the demonstrated visible failure. Keep what works.",parent,VisibleResult(s["passed"]/s["total"],tuple(notes)))
    if child.get("practice",{}).get("passed",0)>s["passed"] and not (set(child["practice"]["incorrect_case_indices"])-set(s["incorrect_case_indices"])):
        break
scored=[r for r in rows if "practice" in r]
winner=max(scored,key=lambda r:(r["practice"]["passed"], bool(r["parent"])),default=None)
heldout={}
if winner:
    hidden=grade.read_split("holdout")
    for r in [winner,parent] if parent and parent is not winner else [winner]:
        heldout[r["id"]]=_grade_word_count(compile_candidate(r["source"],"count_words",("text",)),hidden,explain=False)
report={"task":"word_count","selection_rule":"Strongest visible founder with a demonstrated failure gets the repair turn; highest visible score wins, favoring a distinct revision on a tie; only then score held-out cases.","rows":rows,"selected_parent":parent["id"] if parent else None,"winner":winner["id"] if winner else None,"heldout":heldout}
if winner and parent and winner["parent"]==parent["id"]:
    report["winning_diff"]="".join(unified_diff(parent["source"].splitlines(True),winner["source"].splitlines(True),fromfile=parent["id"],tofile=winner["id"]))
Path("demonstration.json").write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2),flush=True)

