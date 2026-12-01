/**
 * Experimental switchboard: stop repeatedly tuning a model family after
 * three consecutive completed, pre-registered acceptance failures.
 * Incomplete runs and engineering-test failures do not count as evidence.
 */
export function evaluateSwitchRule(history, threshold = 3) {
  if (!Number.isInteger(threshold) || threshold < 1) throw new Error("threshold must be a positive integer");
  if (!Array.isArray(history)) throw new Error("history must be an array");
  const seen = new Set();
  const completed = [];
  for (const item of history) {
    if (!item || typeof item.runId !== "string" || !item.runId.trim()) throw new Error("each run requires a non-empty runId");
    if (seen.has(item.runId)) throw new Error("duplicate runId: " + item.runId);
    seen.add(item.runId);
    if (typeof item.completed !== "boolean") throw new Error("completed must be boolean");
    if (item.completed && !["PASS", "FAIL"].includes(item.outcome)) throw new Error("completed runs require PASS or FAIL outcome");
    if (!item.completed && item.outcome !== "INCOMPLETE") throw new Error("incomplete runs must use INCOMPLETE outcome");
    if (item.completed) completed.push(item);
  }
  let streak = 0;
  for (let i = completed.length - 1; i >= 0 && completed[i].outcome === "FAIL"; i--) streak++;
  return {
    completedEvaluations: completed.length,
    consecutiveFailures: streak,
    switchRequired: streak >= threshold,
    action: streak >= threshold
      ? "RETIRE_CURRENT_FAMILY_AND_REGISTER_A_DIFFERENT_MODEL_CLASS"
      : "CONTINUE_ONLY_WITH_PRE_REGISTERED_DIAGNOSTIC_WORK"
  };
}
