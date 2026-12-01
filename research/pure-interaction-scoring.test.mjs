import assert from "node:assert/strict";
import {UNIFORM_P,brierScore,brierImprovement,mixtureBrierImprovement} from "./pure-interaction-scoring.mjs";
const u=UNIFORM_P;
assert.ok(Math.abs(brierScore(u,u)-(1-u))<1e-15,"uniform Brier identity within floating-point tolerance");
assert.ok(Math.abs(brierImprovement(u,u))<1e-15);
assert.ok(brierImprovement(0.5,0.25)>0,"accurate forecast must have positive improvement");
assert.ok(brierImprovement(0,1)<0,"maximally wrong forecast must have negative improvement");
assert.ok(Math.abs(mixtureBrierImprovement(0,0.9,0.81))<1e-15,"zero-weight expert must equal uniform");
assert.ok(Math.abs(mixtureBrierImprovement(1,0.5,0.25)-brierImprovement(0.5,0.25))<1e-12);
for(const w of [0,0.01,0.25,0.5,0.99,1]){
 const v=mixtureBrierImprovement(w,0.00002,0.0000002);
 assert.ok(Number.isFinite(v));
}
console.log("PASS: Brier sign, uniform baseline, and Bayesian-mixture Brier identities");
