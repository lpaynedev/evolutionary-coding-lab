# Evolutionary Coding Lab: a local repair

Can a local model fix its own code? I started with a small Python word counter and a case it got wrong. The counter was supposed to accept ASCII letters, but it also accepted the Unicode Kelvin sign. Qwen proposed a new version. The revised function passed 7 of 7 practice checks (up from 6), and both versions passed all 8 held-out checks.

## Replay the result

From the checkout with Python 3.11 or newer:

```sh
python replay.py
```

This re-scores the original code and the winning revision with the lab's evaluator. It does not call a model or require a GPU. Compare the two versions in `python_lab/known_broken_word_count.txt` and `example/word_count.py`.

## Try a live repair

The recorded run used Ollama and Qwen 3.8 27B on a local GPU. This benchmark checks for the exact model, quantization and Ollama version stored in `driver/benchmark_pin.json`. It expects the model already loaded at a 65,536-token context on a GPU. It will not download a model or fall back to the cloud.

```sh
python -m python_lab.local_ollama word-count-repair --run-local-model
```

The report gives the starting score, proposal attempts, winning code if there is one, and held-out scores. Models can return different revisions on a fresh run. The OpenClaw plugin is the bridge used by Companion; the replay and live command above do not require OpenClaw.

## What this shows

The lab proposed a change, scored it, and checked for regressions before returning a winner. It does not show that the model learned or that the lab's repair strategy improved across tasks. That's a separate experiment.

## Inspect the full coding loop

[Read Part One](https://lukepayne.web.app/lab/evolutionary-coding-part-1/)
for the walkthrough. [The recorded run](example/loop-results.json) contains
two independently generated candidates, the revision, the visible and
held-out scores, and the exact diff. A got the repair turn because it exposed
a real failure. C fixed it and tied B on visible checks; B was not scored on
the held-out set in this run.

With the same local model already loaded, run the full loop with:

```sh
python show_loop.py
```

The script uses at most four proposals, scores each with a fixed evaluator,
and saves the result as `demonstration.json`.

