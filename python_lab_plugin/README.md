# Evolutionary Coding Lab: OpenClaw Companion plugin

This optional plugin exposes one tool, `evolve_python_lab`, to an owner-controlled
OpenClaw profile on WSL. It is separate from the frozen mini and registers no
service, model provider, shell tool, or extra chat command. The target setup is
OpenClaw 2026.7.1-2 and Node 24.15 or later.

## Run the Part One repair in Companion

Use the Companion prompt in [Part One](https://lukepayne.web.app/lab/evolutionary-coding-part-1/).
The tool has one optional argument, `task`:

- `word-count-repair` starts with the known failing word counter and uses up to
  three local Qwen proposals to fix it.
- `word-count` and `anomaly` (the default) run the corresponding built-in
  Python benchmark with up to eight local Qwen proposals.

The tool does not accept custom prompts, datasets, model identifiers, URLs,
commands, workspaces, or output paths as tool arguments.

The recorded Companion invocation used `word-count-repair`. The revision went
from 6/7 to 7/7 on the public checks, and both versions passed 8/8 held-out
checks. The repair reply shows the before-and-after scores and includes the
winning Python inline only when the revision passes every held-out check
without regressions. Full reports and a separate copy of the winning source are saved
locally under `.python-lab-runs/run-*/`. The chat reply does not include
held-out inputs or labels.

The earlier disposable-profile staging checks were separate from that
later, verified Companion run. To replay its recorded scores without OpenClaw,
Ollama, or a GPU, see the [root README](../README.md#replay-the-result).
The three-candidate run in the root README was a separate standalone demo.

## Operational boundary

Keep the whole reviewed lab in a Linux-owned writable checkout, with this
plugin directory physically inside it. The runner checks for the intended
module there and a reviewed system Python under `/usr/bin`. For the repair,
it invokes:

```sh
/usr/bin/python3 -B -E -s -m python_lab.local_ollama word-count-repair --run-local-model
```

That command runs live inference. Only the approved task token can change.
The wrapper uses a clean environment, a fixed working directory, no shell,
one active child per plugin instance, a 20-minute outer process timeout,
a 512 KiB output cap, and no automatic retries. Python verifies the pinned
local Ollama/Qwen identity and scores candidates with the restricted evaluator.
The wrapper does not evaluate candidate source or use it in commands.
Avoid running this plugin concurrently with a separate CLI pilot on the same host.

## Verify a new WSL checkout without inference

```sh
openclaw --version
/usr/bin/python3 --version
node --test python_lab_plugin/tool.test.mjs
(cd python_lab_plugin && openclaw plugins validate --entry ./openclaw.mjs)
```

The Node tests use an injected process and mock SDK; they do not run Python
or Ollama. The last command validates the plugin entry on your OpenClaw
installation. The package follows the [tagged SDK helper](https://github.com/openclaw/openclaw/blob/v2026.7.1-2/src/plugin-sdk/tool-plugin.ts)
and [tagged authoring workflow](https://github.com/openclaw/openclaw/blob/v2026.7.1-2/docs/plugins/tool-plugins.md).

To try live routing, link the intact plugin directory into an isolated,
owner-only profile and explicitly allowlist `evolve_python_lab`. With the
pinned model loaded, send the Part One prompt. Check the tool receipt and
scores, and treat the returned code as source to inspect rather than a command
to execute.
