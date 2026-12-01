#!/usr/bin/env node
/**
 * One-command reproducible PL5 research runner.
 *
 * Usage:
 *   node research/run-all.mjs --self-test
 *   node research/run-all.mjs --full [csv-path]
 *
 * Runs only committed source files. Reports are deterministic artifacts and are
 * written under research/. They are not committed automatically.
 */
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import process from "node:process";

const ROOT = process.cwd();
const RESEARCH = path.join(ROOT, "research");
const DATA = process.argv[3] && !process.argv[3].startsWith("--") ? process.argv[3] : "pl5_5digit.csv";
const FULL = process.argv.includes("--full");
const SELF = process.argv.includes("--self-test");

function assert(ok, message) { if (!ok) throw new Error(message); }
function run(label, args) {
  const result = spawnSync(process.execPath, args, { cwd: ROOT, encoding: "utf8", maxBuffer: 32 * 1024 * 1024 });
  if (result.stdout) process.stdout.write(result.stdout);
  if (result.stderr) process.stderr.write(result.stderr);
  assert(result.status === 0, label + " failed (exit " + result.status + ")");
  return result.stdout;
}
function sha256(file) { return crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex"); }
function verifyFiles() {
  const required = [
    "research/advanced-validation.mjs",
    "research/advanced-validation.test.mjs",
    "research/evaluate-ipf.mjs",
    "research/evaluate-higher-order.mjs",
    "research/independent-reference.mjs",
    "research/independent-statistical-recheck.mjs",
    "research/forecast-ledger.mjs",
    "research/forecast-ledger.test.mjs",
    "research/experiment-switchboard.mjs",
    "research/experiment-switchboard.test.mjs",
    "research/randomness-structure-audit.mjs",
    "research/randomness-structure-audit.test.mjs",
    "research/acceptance-protocol.md",
    "research/bayesian-subset-ensemble.mjs",
    "research/evaluate-bayesian-subset.mjs",
    "research/bayesian-subset-ensemble.test.mjs",
    "research/pure-interaction-loglinear.mjs",
    "research/pure-interaction-independent.mjs",
    "research/pure-interaction-loglinear.test.mjs",
    "research/pure-interaction-scoring.mjs",
    "research/pure-interaction-scoring.test.mjs",
    "research/evaluate-pure-interaction.mjs",
    DATA
  ];
  for (const file of required) assert(fs.existsSync(path.join(ROOT, file)), "missing required file: " + file);
  return Object.fromEntries(required.map(file => [file, sha256(path.join(ROOT, file))]));
}
function main() {
  assert(fs.existsSync(path.join(ROOT, "package.json")) || fs.existsSync(path.join(ROOT, "worker/package.json")), "repository root not detected");
  const hashes = verifyFiles();
  const nodeMajor = Number(process.versions.node.split(".")[0]);
  assert(nodeMajor >= 22, "Node.js 22 or newer is required");
  run("advanced validation self-test", ["research/advanced-validation.mjs", "--self-test"]);
  run("IPF evaluator self-test", ["research/evaluate-ipf.mjs", "--self-test"]);
  run("higher-order evaluator self-test", ["research/evaluate-higher-order.mjs", "--self-test"]);
  run("Bayesian subset ensemble integrity test", ["research/bayesian-subset-ensemble.test.mjs"]);
  run("pure-interaction model integrity test", ["research/pure-interaction-loglinear.test.mjs"]);
  run("pure-interaction scoring regression test", ["research/pure-interaction-scoring.test.mjs"]);
  run("prospective forecast ledger integrity test", ["--test", "research/forecast-ledger.test.mjs"]);
  run("three-strike experiment switchboard test", ["--test", "research/experiment-switchboard.test.mjs"]);
  run("randomness structure audit test", ["--test", "research/randomness-structure-audit.test.mjs"]);
  if (SELF && !FULL) {
    console.log(JSON.stringify({ status: "SELF_TESTS_PASSED", node: process.version, sourceSha256: hashes }, null, 2));
    return;
  }
  assert(FULL, "choose --self-test or --full");
  run("locked pairwise IPF retrospective evaluation", ["research/evaluate-ipf.mjs", DATA]);
  run("orders 2-5 prequential evaluation", ["research/evaluate-higher-order.mjs", DATA]);
  run("hierarchical pure-interaction prequential evaluation", ["research/evaluate-pure-interaction.mjs", DATA]);
  run("Bayesian subset prequential evaluation", ["research/evaluate-bayesian-subset.mjs", DATA]);
  const report = path.join(RESEARCH, "higher-order-evaluation-report.json");
  assert(fs.existsSync(report), "higher-order report missing after evaluator");
  run("independent statistical recheck", ["research/independent-statistical-recheck.mjs"]);
  const recheck = path.join(RESEARCH, "independent-statistical-recheck.json");
  assert(fs.existsSync(recheck), "independent recheck report missing");
  const summary = {
    status: "COMPUTATION_COMPLETED_NOT_MODEL_ACCEPTANCE",
    node: process.version,
    data: { file: DATA, sha256: hashes[DATA] },
    sources: hashes,
    reports: [
      "research/ipf-evaluation-report.json",
      "research/higher-order-evaluation-report.json",
      "research/independent-statistical-recheck.json"
    ],
    higherOrderGates: JSON.parse(fs.readFileSync(report, "utf8")).gates,
    bayesianSubsetDecision: JSON.parse(fs.readFileSync(path.join(RESEARCH, "bayesian-subset-evaluation.json"), "utf8")).decision,
    pureInteractionDecision: JSON.parse(fs.readFileSync(path.join(RESEARCH, "pure-interaction-evaluation.json"), "utf8")).decision,
    independentGates: JSON.parse(fs.readFileSync(recheck, "utf8")).gates,
    note: "Successful execution proves reproducibility of this run only. It does not establish predictive superiority or prospective confirmation."
  };
  fs.writeFileSync(path.join(RESEARCH, "run-all-summary.json"), JSON.stringify(summary, null, 2) + "\n");
  console.log(JSON.stringify(summary, null, 2));
}
main();
