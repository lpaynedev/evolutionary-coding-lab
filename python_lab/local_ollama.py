"""Explicit loopback-only transport for the pinned model. Never runs on import."""
import argparse
from http.client import HTTPConnection
import json
from pathlib import Path

from model_proposals.adapter import MAX_RESPONSE_BYTES, MODEL, URL
from python_lab.harness import TASKS, run_task


CONTEXT = 65_536
REQUEST_TIMEOUT = 135


def _local(method, path, value=None, *, timeout=8):
    if path not in ("/api/tags", "/api/version", "/api/ps", "/api/generate"):
        raise ValueError("unsupported local Ollama route")
    if (method, path) not in {("GET", "/api/version"), ("GET", "/api/tags"), ("GET", "/api/ps"),
                                ("POST", "/api/generate")}:
        raise ValueError("unsupported local Ollama request")
    conn = HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        body = None if value is None else json.dumps(value, allow_nan=False).encode()
        conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"local Ollama returned HTTP {response.status}; no retry")
        content = response.read(MAX_RESPONSE_BYTES + 1)
        if len(content) > MAX_RESPONSE_BYTES:
            raise RuntimeError("local Ollama response exceeded the byte limit")
        return content
    finally:
        conn.close()


def inventory():
    version = json.loads(_local("GET", "/api/version"))
    tags = json.loads(_local("GET", "/api/tags"))
    matches = [model for model in tags["models"] if model["name"] == MODEL]
    if len(matches) != 1:
        raise RuntimeError("pinned local Ollama model missing; no downloads attempted")
    m = matches[0]
    return {"backend": "ollama", "origin": "local", "cloud_fallback": False,
            "ollama_version": version["version"], "model": MODEL, "digest": m["digest"],
            "quantization": m["details"]["quantization_level"]}


def generate(url, request):
    if url != URL or request.get("model") != MODEL:
        raise ValueError("only the exact pinned loopback route and model are permitted")
    def require_gpu():
        active = json.loads(_local("GET", "/api/ps"))["models"]
        if not any(m.get("name") == MODEL and m.get("context_length") == CONTEXT
                   and m.get("size_vram", 0) > 0 for m in active):
            raise RuntimeError("warm the pinned 65,536-context GPU model in the local Ollama app first")

    require_gpu()
    payload = {**request, "options": {**request["options"], "num_ctx": CONTEXT}}
    result = _local("POST", "/api/generate", payload, timeout=REQUEST_TIMEOUT)
    require_gpu()
    return result


def run_word_count_repair(transport, model_inventory):
    from driver.benchmark_pin import verify_local_baseline
    from fixture.word_count.evaluator import grade
    from python_candidates import compile_candidate
    from python_lab.harness import _grade_word_count
    from python_lab.seeded_word_revision import challenge

    verify_local_baseline(model_inventory())
    parent = Path(__file__).with_name("known_broken_word_count.txt").read_text(encoding="utf-8")
    # Only the public cases and the known failing input reach the proposer.
    result = challenge(parent, transport, model_inventory, lambda _: None, lambda _: None, limit=3)
    winner = result["winner"]
    final = None
    if winner is not None:
        holdout = grade.read_split("holdout")
        starter = compile_candidate(parent, "count_words", ("text",))
        child = compile_candidate(winner["source"], "count_words", ("text",))
        old = _grade_word_count(starter, holdout, explain=True)
        new = _grade_word_count(child, holdout, explain=True)
        lost = set(new["incorrect_case_indices"]) - set(old["incorrect_case_indices"])
        final = {"parent": old["passed"], "child": new["passed"], "total": new["total"],
                 "regressions": len(lost)}
    return {"task": "word-count-repair", "filename": "word_count.py",
            "model_requests": result["model_requests"], "attempts": result["attempts"],
            "parent_passed": result["parentVisible"]["passed"],
            "public_total": result["parentVisible"]["total"], "winner": winner, "holdout": final}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*TASKS, "word-count-repair"))
    parser.add_argument("--run-local-model", action="store_true", required=True)
    args = parser.parse_args()
    if args.task == "word-count-repair":
        result = run_word_count_repair(generate, inventory)
    else:
        result = run_task(args.task, generate, inventory)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
