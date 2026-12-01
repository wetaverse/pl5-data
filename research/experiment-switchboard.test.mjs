import test from "node:test";
import assert from "node:assert/strict";
import { evaluateSwitchRule } from "./experiment-switchboard.mjs";

test("three completed failures trigger a model-family switch", () => {
  const history = ["a", "b", "c"].map(runId => ({ runId, completed: true, outcome: "FAIL" }));
  const result = evaluateSwitchRule(history);
  assert.equal(result.consecutiveFailures, 3);
  assert.equal(result.switchRequired, true);
  assert.equal(result.action, "RETIRE_CURRENT_FAMILY_AND_REGISTER_A_DIFFERENT_MODEL_CLASS");
});

test("incomplete runs do not count and a completed pass resets the streak", () => {
  const history = [
    { runId: "a", completed: true, outcome: "FAIL" },
    { runId: "b", completed: true, outcome: "FAIL" },
    { runId: "c", completed: false, outcome: "INCOMPLETE" },
    { runId: "d", completed: true, outcome: "PASS" },
    { runId: "e", completed: true, outcome: "FAIL" }
  ];
  const result = evaluateSwitchRule(history);
  assert.equal(result.consecutiveFailures, 1);
  assert.equal(result.switchRequired, false);
});

test("engineering failures and duplicate experiment IDs cannot be counted as evidence", () => {
  assert.throws(() => evaluateSwitchRule([{ runId: "a", completed: true, outcome: "TEST_FAILURE" }]), /PASS.*FAIL/);
  assert.throws(() => evaluateSwitchRule([
    { runId: "a", completed: true, outcome: "FAIL" },
    { runId: "a", completed: true, outcome: "FAIL" }
  ]), /duplicate runId/);
});

test("threshold is explicit and validated", () => {
  assert.equal(evaluateSwitchRule([
    { runId: "a", completed: true, outcome: "FAIL" },
    { runId: "b", completed: true, outcome: "FAIL" }
  ], 2).switchRequired, true);
  assert.throws(() => evaluateSwitchRule([], 0), /positive integer/);
});
