# Full Python lab: OpenClaw staging plugin

This package is separate from the frozen mini. It stages exactly one optional
agent tool, `evolve_python_lab`, for an owner-controlled disposable WSL
OpenClaw profile. No service, model provider, shell tool, or extra chat command
is registered. Target compatibility is OpenClaw 2026.7.1-2 / Node 24.15+;
the real SDK was not available in the staging workspace.

## Intended ordinary-language entry

> Build a small Python anomaly detector on the built-in synthetic data. Try
> three generations and tell me why the winner survived.

The tool's only argument is an optional `task`: `anomaly` (default) or
`word-count`. It launches the reviewed Python pilot for at most eight local
Qwen generation requests. It does not take a dataset, prompt, model identifier,
URL, command line, workspace, or artifact destination from chat. This is one
evolutionary run, not an equal-budget comparison.

The reply shows each generation, parent/candidate and visible scores,
retention, the aggregate final result if one exists, and the location of the
private JSON report and optional winning source. Full source and raw
diagnostics stay in `.python-lab-runs/run-*/` in the checkout, not in the
model-facing response. Inspect the report or winning source as data rather
than executing the candidate. Neither final-case inputs nor their labels are
returned. If no valid candidate survives, the reply explicitly says so.

## Operational boundary

Keep the whole reviewed lab in a Linux-owned writable checkout, with this
plugin directory physically inside it. The runner checks for the intended
module there and a reviewed system Python under `/usr/bin`. It invokes only:

```sh
/usr/bin/python3 -B -E -s -m python_lab.local_ollama anomaly --run-local-model
```

The command above is live inference, not the test command. Only the approved
task token can change. The JS wrapper uses a clean environment, fixed working
directory, no shell, one active child per plugin instance, a 12-minute process
limit and 512 KiB output cap, and no retries. Python verifies the pinned local
Ollama/Qwen identity and uses its existing restricted evaluator. The JS wrapper
never evaluates source or concatenates it into commands. Do not run this
plugin concurrently with a separate CLI pilot on the same host.

## Verify next, without inference

From the intact reviewed checkout on the authorized WSL host:

```sh
openclaw --version
/usr/bin/python3 --version
node --test python_lab_plugin/tool.test.mjs
(cd python_lab_plugin && openclaw plugins validate --entry ./openclaw.mjs)
```

The offline Node test uses a mock SDK factory and injected process outputs; it
does not spawn Python or use Ollama. The final line imports static OpenClaw
metadata only and is the next unverified real-host check. The package uses
the [exact tagged SDK helper](https://github.com/openclaw/openclaw/blob/v2026.7.1-2/src/plugin-sdk/tool-plugin.ts)
and [tagged authoring workflow](https://github.com/openclaw/openclaw/blob/v2026.7.1-2/docs/plugins/tool-plugins.md).

Only after validation and separate authorization for activation and the
local-model run: link the intact plugin path into an isolated owner-only
profile (not a copied stand-alone package), explicitly allowlist the
optional `evolve_python_lab` tool, and submit the example request. Confirm the
tool receipt, the existence and contents of the generated local report, and
the absence of raw source and final-case labels from the chat tool result.
No profile changes or live inference were made while staging this package.
