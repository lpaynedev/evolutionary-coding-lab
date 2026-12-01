import assert from "node:assert/strict";
import { lstat, mkdtemp, readFile, rm, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";

import { buildPlugin, runPilot, saveRun } from "./tool.mjs";

// Mirrors the tagged SDK metadata and tool factory signature, not a live host.
const SDK = (spec) => ({ ...spec, tools: spec.tools((tool) => tool) });

function makeReport(task = "anomaly", rejected = false) {
  const parents = [null, null, null, null, 4, 3, 6, 5];
  const attempts = Array.from({ length: 8 }, (_, i) => ({
    id: i + 1, generation: i < 4 ? 1 : i < 6 ? 2 : 3,
    parent: rejected ? null : parents[i], source: rejected ? null : "# INERT_TEST_SOURCE\npass\n",
    visible: rejected ? null : { score: (i + 1) / 10, feedback: ["INERT_TEST_FEEDBACK"] },
    diff: !rejected && i >= 4 ? "--- a\n+++ b\n@@\n-INERT_TEST_SOURCE\n+changed\n" : null,
    rejection: rejected ? "INERT_TEST_REJECTION" : null,
  }));
  return {
    task, filename: task === "anomaly" ? "detector.py" : "word_count.py",
    attempts, generations: [[1, 2, 3, 4], [5, 6], [7, 8]].map((proposed, i) => ({
      generation: i + 1, proposed, retained: rejected ? [] : proposed.slice(-2).reverse(),
      selection_rule: "top two visible scores; incumbents win ties",
    })),
    winner: rejected ? null : attempts[7], final_score: rejected ? null : 0.75,
    final_rejection: null, model_requests: 8,
  };
}

async function localFolder(t, prefix) {
  const root = await mkdtemp(join(tmpdir(), prefix));
  t.after(() => rm(root, { recursive: true, force: true }));
  return root;
}

test("manifest, package and exactly one optional typed SDK tool agree", async () => {
  const read = async (file) => JSON.parse(await readFile(new URL(file, import.meta.url), "utf8"));
  const manifest = await read("openclaw.plugin.json");
  const pkg = await read("package.json");
  const plugin = buildPlugin(SDK);
  assert.equal(plugin.id, manifest.id);
  assert.equal(plugin.description, manifest.description);
  assert.deepEqual(pkg.openclaw.extensions, ["./openclaw.mjs"]);
  assert.deepEqual(plugin.tools.map((tool) => tool.name), manifest.contracts.tools);
  assert.equal(plugin.tools[0].optional, manifest.toolMetadata.evolve_python_lab.optional);
  assert.deepEqual(plugin.tools[0].parameters, {
    type: "object",
    properties: { task: { type: "string", enum: ["anomaly", "word-count", "word-count-repair"], default: "anomaly" } },
    additionalProperties: false,
  });
  assert.match(await readFile(new URL("openclaw.mjs", import.meta.url), "utf8"),
    /import \{ defineToolPlugin \} from "openclaw\/plugin-sdk\/tool-plugin"/);
});

test("default task, fixed launch, private artifacts, bounded chat without raw model text", async (t) => {
  const root = await localFolder(t, "python-lab-plugin-test-");
  const signal = new AbortController().signal;
  let calls = 0;
  const plugin = buildPlugin(SDK, { locate: async () => root,
    run: (task, cwd, abort) => runPilot(task, cwd, abort, async (binary, args, options) => {
      calls++;
      assert.equal(binary, "/usr/bin/python3");
      assert.deepEqual(args, ["-B", "-E", "-s", "-m", "python_lab.local_ollama", "anomaly", "--run-local-model"]);
      assert.equal(options.cwd, root);
      assert.deepEqual(options.env, { LANG: "C.UTF-8" });
      assert.equal(options.shell, false);
      assert.equal(options.signal, signal);
      assert.ok(options.timeout <= 20 * 60_000);
      assert.ok(options.maxBuffer <= 512 * 1024);
      assert.equal(options.killSignal, "SIGKILL");
      return { stdout: JSON.stringify(makeReport()), stderr: "INERT_STDERR" };
    }),
  });
  const text = await plugin.tools[0].execute({}, {}, { signal });
  assert.equal(calls, 1);
  assert.match(text, /Local Python pilot: anomaly; 8 model requests/);
  assert.match(text, /Gen 2: #5 revision of #4 \(\+1\/-1 lines\): 50.0%/);
  assert.match(text, /Winner #8: 80.0% visible; 75.0% on separate final cases/);
  assert.match(text, /comparison against other search methods/);
  assert.match(text, /INERT_TEST_SOURCE/);
  assert.doesNotMatch(text, /INERT_TEST_FEEDBACK|INERT_STDERR|\/tmp\//);
  assert.ok(text.length <= 1200);
  const { readdir } = await import("node:fs/promises");
  const [folder] = await readdir(join(root, ".python-lab-runs"));
  assert.ok(folder);
  const local = join(root, ".python-lab-runs", folder, "report.json");
  assert.doesNotMatch(text, /run-\w+\/report/);
  assert.equal((await lstat(local)).mode & 0o777, 0o600);
  assert.deepEqual(JSON.parse(await readFile(local, "utf8")), makeReport());
  assert.equal(await readFile(join(dirname(local), "detector.py"), "utf8"), makeReport().winner.source);
});

test("closed args reject options and approval is not delegated to a path parameter", async () => {
  const plugin = buildPlugin(SDK, { locate: async () => assert.fail("invalid args reached launch") });
  for (const args of [null, [], "anomaly", { task: null }, { task: "__proto__" }, { task: "../word-count" },
    { task: "anomaly", cwd: "/unapproved" }, { model: "default" }, { seed: 9 }]) {
    assert.match(await plugin.tools[0].execute(args), /^Choose the built-in/);
  }
});

test("word-count and rejected-only runs remain honest", async () => {
  const report = makeReport("word-count", true);
  const plugin = buildPlugin(SDK, { locate: async () => "/reviewed",
    run: async (task) => {
      assert.equal(task, "word-count");
      return JSON.stringify(report);
    }, save: async (_, result) => {
      assert.equal(result.winner, null);
      return { report: ".python-lab-runs/run-fixture/report.json", winner: null };
    },
  });
  const text = await plugin.tools[0].execute({ task: "word-count" });
  assert.match(text, /word-count; 8 model requests, exact-case accuracy/);
  assert.match(text, /No valid winner; final cases were not scored/);
  assert.doesNotMatch(text, /Winning source|INERT|Final examples:/);
});

test("malformed, oversized, unexpected final data, or inconsistent winner never get artifacted", async () => {
  const good = makeReport();
  for (const raw of ["not JSON", "q".repeat(512 * 1024 + 1),
    JSON.stringify({ ...good, final_cases: "INERT_FINAL_LABELS" }),
    JSON.stringify({ ...good, winner: { ...good.winner, source: "not the finalist source" } }),
    JSON.stringify({ ...good, filename: "../unauthorized.py" })]) {
    const plugin = buildPlugin(SDK, { locate: async () => "/reviewed", run: async () => raw,
      save: async () => assert.fail("unverified report saved"),
    });
    const text = await plugin.tools[0].execute();
    assert.match(text, /could not produce a verified result/);
    assert.doesNotMatch(text, /INERT|report\.json/);
  }
});

test("busy runs never invoke twice; cancellation returns without retry", async () => {
  const abort = new AbortController();
  let requested;
  const waiting = new Promise((resolve) => { requested = resolve; });
  let calls = 0;
  const plugin = buildPlugin(SDK, { locate: async () => "/reviewed",
    run: async (_task, _root, signal) => {
      calls++;
      requested();
      return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
    }, save: async () => assert.fail("cancelled report saved"),
  });
  const first = plugin.tools[0].execute({}, {}, { signal: abort.signal });
  await waiting;
  assert.match(await plugin.tools[0].execute(), /already active/);
  abort.abort();
  assert.match(await first, /interrupted.*No retry/);
  assert.equal(calls, 1);
});

test("artifact writer rejects unexpected filename and existing symlink", async (t) => {
  const root = await localFolder(t, "python-lab-runroot-test-");
  const other = await localFolder(t, "python-lab-other-test-");
  await assert.rejects(saveRun(root, { ...makeReport(), filename: "../unapproved.py" }), /report target/);
  await symlink(other, join(root, ".python-lab-runs"));
  await assert.rejects(saveRun(root, makeReport()), /private artifact directory/);
});

test("bounded seeded repair reports before/after without requesting shell or exposing held-out inputs", async () => {
  const winner = { id: 1, rejection: null, visible: { passed: 7 }, deltaPassed: 1,
    diff: "-old\n+new", astDistinct: true, source: "def count_words(text):\n    return {}\n" };
  const report = {task: "word-count-repair", filename: "word_count.py", model_requests: 1,
    attempts: [winner], parent_passed: 6, public_total: 7, winner,
    holdout: {parent: 8, child: 8, total: 8, regressions: 0} };
  const make = () => buildPlugin(SDK, {locate: async () => "/reviewed",
    run: async () => JSON.stringify(report), save: async () => ({})}).tools[0];
  assert.match(await make().execute({task:"word-count-repair"}), /6\/7[\s\S]*7\/7[\s\S]*8\/8 before, 8\/8 after[\s\S]*def count_words/);
  report.holdout.child = 7;
  report.holdout.regressions = 1;
  const rejected = await make().execute({task:"word-count-repair"});
  assert.match(rejected, /did not clear the release check/);
  assert.doesNotMatch(rejected, /def count_words/);
});
