import assert from "node:assert/strict";
import { BayesianSubsetEnsemble, JOINT_STATE_COUNT } from "./bayesian-subset-ensemble.mjs";

const model = new BayesianSubsetEnsemble();
assert.equal(JOINT_STATE_COUNT, 100000);
assert.ok(Math.abs(model.probabilities("00000") - 1 / 100000) < 1e-15);
const before = model.snapshot();
assert.equal(before.observations, 0);
assert.ok(Math.abs(before.posteriorWeights.uniform - 0.5) < 1e-12);
const scored = model.update("00000");
assert.ok(Number.isFinite(scored.logLoss));
assert.equal(model.snapshot().observations, 1);
const p = model.probabilities("00000");
assert.ok(Number.isFinite(p) && p > 0);
const vector = model.forecastVector();
let total = 0;
for (const x of vector) { assert.ok(Number.isFinite(x) && x >= 0); total += x; }
assert.ok(Math.abs(total - 1) < 1e-9);
assert.ok(vector[0] > 0);
console.log("PASS: Bayesian subset ensemble preserves leading zeroes, prequential updates and normalized full-joint forecasts");
