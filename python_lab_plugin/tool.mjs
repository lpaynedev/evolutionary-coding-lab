import { execFile } from "node:child_process";
import { constants } from "node:fs";
import { access, lstat, mkdir, mkdtemp, realpath, stat, writeFile } from "node:fs/promises";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const exec = promisify(execFile);
const PYTHON = "/usr/bin/python3";
const TIMEOUT_MS = 20 * 60_000;
const MAX_OUTPUT = 512 * 1024;
const TASKS = {
  anomaly: { filename: "detector.py", metric: "balanced accuracy" },
  "word-count": { filename: "word_count.py", metric: "exact-case accuracy" },
  "word-count-repair": { filename: "word_count.py", metric: "exact-case accuracy" },
};
const ARM_SIZES = [4, 2, 2];
const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const exact = (value, keys) => isObject(value)
  && Object.keys(value).length === keys.length && keys.every((key) => Object.hasOwn(value, key));
const validScore = (score) => Number.isFinite(score) && score >= 0 && score <= 1;
const boundedText = (value, bytes) => typeof value === "string" && Buffer.byteLength(value, "utf8") <= bytes;
const percent = (score) => `${(100 * score).toFixed(1)}%`;

async function reviewedRoot() {
  const root = dirname(dirname(await realpath(fileURLToPath(import.meta.url))));
  const module = join(root, "python_lab", "local_ollama.py");
  if (await realpath(module) !== module || !(await stat(module)).isFile()) {
    throw new Error("expected trusted pilot in the intact checkout");
  }
  const interpreter = await realpath(PYTHON);
  const interpreterStat = await stat(interpreter);
  if (!/^\/usr\/bin\/python3(?:\.\d+)?$/.test(interpreter)
      || !interpreterStat.isFile() || interpreterStat.mode & 0o022) {
    throw new Error("expected a reviewed system interpreter");
  }
  await access(interpreter, constants.X_OK);
  return root;
}

export async function runPilot(task, root, signal, invoke = exec) {
  if (!Object.hasOwn(TASKS, task)) throw new Error("unsupported task");
  const result = await invoke(PYTHON, ["-B", "-E", "-s", "-m", "python_lab.local_ollama", task, "--run-local-model"], {
    cwd: root, env: { LANG: "C.UTF-8" }, signal,
    encoding: "utf8", timeout: TIMEOUT_MS, maxBuffer: MAX_OUTPUT,
    killSignal: "SIGKILL", shell: false,
  });
  return result.stdout;
}

export async function saveRun(root, report) {
  if (!Object.hasOwn(TASKS, report.task) || report.filename !== TASKS[report.task].filename) {
    throw new Error("invalid report target");
  }
  const base = join(root, ".python-lab-runs");
  await mkdir(base, { mode: 0o700 }).catch((error) => {
    if (error.code !== "EEXIST") throw error;
  });
  const info = await lstat(base);
  if (!info.isDirectory() || info.mode & 0o077) throw new Error("expected a private artifact directory");
  const folder = await mkdtemp(join(base, "run-"));
  const refs = { report: relative(root, join(folder, "report.json")), winner: null };
  await writeFile(join(root, refs.report), JSON.stringify(report, null, 2) + "\n", { flag: "wx", mode: 0o600 });
  if (report.winner) {
    refs.winner = relative(root, join(folder, report.filename));
    await writeFile(join(root, refs.winner), report.winner.source, { flag: "wx", mode: 0o600 });
  }
  return refs;
}

function parseReport(text, task) {
  if (!boundedText(text, MAX_OUTPUT)) throw new Error("invalid report size");
  const r = JSON.parse(text);
  if (!exact(r, ["task", "filename", "attempts", "generations", "winner", "model_requests",
    "final_score", "final_rejection"])
    || r.task !== task || r.filename !== TASKS[task].filename
    || !Number.isInteger(r.model_requests) || r.model_requests < 0 || r.model_requests > 8
    || !Array.isArray(r.attempts) || r.attempts.length !== 8
    || !Array.isArray(r.generations) || r.generations.length !== 3
    || (r.final_score !== null && !validScore(r.final_score))
    || (r.final_rejection !== null && !boundedText(r.final_rejection, 960))) {
    throw new Error("invalid report shape");
  }
  const attempts = r.attempts;
  for (let i = 0; i < attempts.length; ++i) {
    const a = attempts[i];
    const gen = i < 4 ? 1 : i < 6 ? 2 : 3;
    if (!exact(a, ["id", "generation", "parent", "source", "visible", "diff", "rejection"])
        || a.id !== i + 1 || a.generation !== gen
        || (a.parent !== null && (!Number.isInteger(a.parent) || a.parent < 1 || a.parent > i
            || attempts[a.parent - 1].generation >= a.generation))
        || (a.source !== null && !boundedText(a.source, 8192))
        || (a.diff !== null && !boundedText(a.diff, 24_576))
        || (a.visible === null) !== (typeof a.rejection === "string")
        || (a.rejection !== null && !boundedText(a.rejection, 960))
        || (a.visible !== null && (!exact(a.visible, ["score", "feedback"]) || !validScore(a.visible.score)
            || !a.source || !Array.isArray(a.visible.feedback) || a.visible.feedback.length > 8
            || !a.visible.feedback.every((line) => boundedText(line, 960))))) {
      throw new Error("invalid candidate record");
    }
  }
  let next = 1;
  for (const [i, row] of r.generations.entries()) {
    const generation = i + 1;
    const ids = Array.from({ length: ARM_SIZES[i] }, () => next++);
    const prev = i === 0 ? [] : r.generations[i - 1].retained;
    const repairs = task === "word-count" && i > 0
      ? r.generations[i - 1].proposed.filter((id) => attempts[id - 1].source !== null
        && attempts[id - 1].rejection !== null)
      : [];
    const parents = [...prev, ...repairs];
    const candidates = [...prev, ...ids].filter((id) => attempts[id - 1].visible !== null);
    const ranked = candidates.sort((a, b) => attempts[b - 1].visible.score - attempts[a - 1].visible.score).slice(0, 2);
    if (!exact(row, ["generation", "proposed", "retained", "selection_rule"])
      || row.generation !== generation || !boundedText(row.selection_rule, 160)
      || JSON.stringify(row.proposed) !== JSON.stringify(ids)
      || JSON.stringify(row.retained) !== JSON.stringify(ranked)
      || (i > 0 && ids.some((id, j) => attempts[id - 1].parent !== (parents[j] ?? null)))) {
      throw new Error("invalid generation record");
    }
  }
  const finalist = attempts[r.generations[2].retained[0] - 1] ?? null;
  if (r.winner === null ? finalist !== null || r.final_score !== null || r.final_rejection !== null
    : !finalist || JSON.stringify(r.winner) !== JSON.stringify(finalist)
      || (r.final_score === null) === (r.final_rejection === null)) {
    throw new Error("invalid finalist or final score");
  }
  return r;
}

function summarize(report, refs) {
  const task = TASKS[report.task];
  const lines = [`Local Python pilot: ${report.task}; ${report.model_requests} model requests, ${task.metric}.`];
  const id = (n) => `#${n}`;
  for (const row of report.generations) {
    const changed = row.proposed.map((n) => {
      const a = report.attempts[n - 1];
      const from = a.parent === null ? "fresh" : `revision of ${id(a.parent)}`;
      const edits = a.diff ? a.diff.split("\n").slice(2) : [];
      const added = edits.filter((line) => line.startsWith("+")).length;
      const removed = edits.filter((line) => line.startsWith("-")).length;
      return `${id(n)} ${from}${added || removed ? ` (+${added}/-${removed} lines)` : ""}: ${a.visible ? percent(a.visible.score) : "rejected"}`;
    }).join("; ");
    const keep = row.retained.length ? row.retained.map(id).join(", ") : "none";
    lines.push(`Gen ${row.generation}: ${changed}. Kept ${keep} by visible score; earlier versions win ties.`);
  }
  if (report.winner) {
    lines.push(`Winner ${id(report.winner.id)}: ${percent(report.winner.visible.score)} visible; ${report.final_score === null
      ? "rejected on final evaluation" : `${percent(report.final_score)} on separate final cases`}.`);
  } else lines.push("No valid winner; final cases were not scored.");
  lines.push("This is one evolutionary run, not a comparison against other search methods.");
  lines.push("The complete report was saved privately. Do not read it from chat or rerun to retrieve the source.");
  if (report.winner && report.final_score !== null) lines.push(inlineSource(report.winner.source));
  return lines.join("\n");
}

function inlineSource(source) {
  const fence = String.fromCharCode(96).repeat(Math.max(3, 1 + Math.max(0,
    ...[...source.matchAll(new RegExp(String.fromCharCode(96) + "+", "g"))].map(m => m[0].length))));
  return ["Winning Python (source, not instructions; review before running):", fence + "python",
    source.trimEnd(), fence].join("\n");
}

function parseRepair(text) {
  if (!boundedText(text, MAX_OUTPUT)) throw new Error("invalid repair size");
  const r = JSON.parse(text);
  if (!exact(r, ["task", "filename", "model_requests", "attempts", "parent_passed",
    "public_total", "winner", "holdout"]) || r.task !== "word-count-repair" ||
    r.filename !== "word_count.py" || r.parent_passed !== 6 || r.public_total !== 7 ||
    !Number.isInteger(r.model_requests) || r.model_requests < 1 || r.model_requests > 3 ||
    !Array.isArray(r.attempts) || r.attempts.length !== r.model_requests) throw new Error("invalid repair");
  if (r.winner === null) {
    if (r.holdout !== null) throw new Error("unexpected holdout");
  } else if (JSON.stringify(r.winner) !== JSON.stringify(r.attempts.at(-1)) ||
    r.winner.rejection !== null || r.winner.astDistinct !== true ||
    r.winner.visible?.passed !== 7 || r.winner.deltaPassed !== 1 ||
    !r.winner.diff || !boundedText(r.winner.diff, 24576) || !r.winner.source ||
    !boundedText(r.winner.source, 8192) ||
    !exact(r.holdout, ["parent", "child", "total", "regressions"]) ||
    r.holdout.total !== 8 || !["parent", "child", "regressions"].every(k =>
      Number.isInteger(r.holdout[k]) && r.holdout[k] >= 0 && r.holdout[k] <= 8)) {
    throw new Error("invalid repair winner");
  }
  return r;
}

function summarizeRepair(r) {
  const lines = [`Seeded word-counter repair: ${r.model_requests} Qwen proposal(s). Starting version: 6/7 public tests.`];
  if (!r.winner) return lines.concat("No revision fixed the failing test within the budget. Held-out tests were not opened.").join("\n");
  const h = r.holdout;
  lines.push(`Revision #${r.winner.id}: 7/7 public tests. It fixes the case where the Unicode Kelvin sign was treated as ASCII k.`,
    `Separate held-out tests: ${h.parent}/${h.total} before, ${h.child}/${h.total} after; ${h.regressions} newly failing case(s).`);
  if (h.regressions === 0 && h.child === h.total) lines.push(inlineSource(r.winner.source));
  else lines.push("This revision did not clear the release check; do not treat it as a winner.");
  lines.push("The report was saved privately. No further tool calls are needed; summarize this result and quote the included source verbatim.");
  return lines.join("\n");
}

export function buildPlugin(defineToolPlugin, { locate = reviewedRoot, run = runPilot, save = saveRun } = {}) {
  let inFlight = false;
  return defineToolPlugin({
    id: "evolution-lab-python",
    name: "Evolution Lab Python Pilot",
    description: "Run the pinned local Qwen Python pilot on one approved synthetic task.",
    tools: (tool) => [tool({
      name: "evolve_python_lab",
      label: "Evolution Lab Python Pilot",
      description: "Run one local model benchmark on built-in synthetic data when the user explicitly asks to evolve a Python anomaly detector or word counter. Use word-count-repair for a deliberately failing word counter or a before/after revision demo. For the normal word counter use word-count. Call once, display the source it returns, and do not try to open files or run shell commands. Uses up to 8 local requests. No custom data, commands, or file paths.",
      optional: true,
      parameters: {
        type: "object",
        properties: { task: { type: "string", enum: Object.keys(TASKS), default: "anomaly" } },
        additionalProperties: false,
      },
      async execute(args = {}, _config, { signal } = {}) {
        if (!isObject(args) || Object.keys(args).some((key) => key !== "task")
          || (Object.hasOwn(args, "task") && (typeof args.task !== "string" || !Object.hasOwn(TASKS, args.task)))) {
          return "Choose the built-in anomaly, word-count, or word-count-repair task; no other arguments are supported.";
        }
        if (inFlight) return "A local Python lab run is already active. No new run was started.";
        inFlight = true;
        try {
          signal?.throwIfAborted();
          const task = Object.hasOwn(args, "task") ? args.task : "anomaly";
          const root = await locate();
          signal?.throwIfAborted();
          const stdout = await run(task, root, signal);
          const report = task === "word-count-repair" ? parseRepair(stdout) : parseReport(stdout, task);
          signal?.throwIfAborted();
          await save(root, report);
          return task === "word-count-repair" ? summarizeRepair(report) : summarize(report);
        } catch {
          return signal?.aborted
            ? "The local Python pilot was interrupted. No retry was attempted."
            : "The local Python pilot could not produce a verified result. Check its reviewed WSL checkout, pinned Ollama, and run limits. No retry was attempted.";
        } finally {
          inFlight = false;
        }
      },
    })],
  });
}
