import assert from "node:assert/strict";
import {PureInteractionLogLinear,PURE_INTERACTION_STATES} from "./pure-interaction-loglinear.mjs";
import {independentPureInteractionForecast} from "./pure-interaction-independent.mjs";
const m=new PureInteractionLogLinear();
for(let i=0;i<1000;i++)m.update(String((i*7919)%100000).padStart(5,"0"));
const f=m.forecast();
assert.equal(f.probabilities.length,PURE_INTERACTION_STATES);
assert.ok(Math.abs(f.sum-1)<1e-10);
assert.ok(f.probabilities.every(x=>Number.isFinite(x)&&x>0));
const independent=independentPureInteractionForecast(Array.from({length:1000},(_,i)=>String((i*7919)%100000).padStart(5,"0")));
let maxReferenceError=0;
for(let i=0;i<PURE_INTERACTION_STATES;i++)maxReferenceError=Math.max(maxReferenceError,Math.abs(f.probabilities[i]-independent[i]));
assert.ok(maxReferenceError<1e-12,"independent full-vector reference mismatch: "+maxReferenceError);
const d=m.diagnostics();
for(const x of Object.values(d.terms))assert.ok(x.maxZeroSumError<1e-10);
const before=m.score("01234");
assert.ok(Number.isFinite(before.logLoss)&&Number.isFinite(before.brier));
assert.ok(before.actualProbability>0&&before.actualProbability<1);
const m2=new PureInteractionLogLinear();
for(let i=0;i<1000;i++)m2.update(String((i*7919)%100000).padStart(5,"0"));
const f2=m2.forecast();
for(let i=0;i<PURE_INTERACTION_STATES;i++)assert.equal(f.probabilities[i],f2.probabilities[i]);
assert.throws(()=>new PureInteractionLogLinear().forecast(),/at least one/);

// Synthetic known-signal recovery: a genuine 20% diagonal dependence in
// positions 1-2 must be recovered without injecting any other interactions.
let seed=0x51f15e;
function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
const signal=new PureInteractionLogLinear({alphaPerCell:30,tauByOrder:[0,100,500,1e9,1e9,1e9]});
for(let i=0;i<60000;i++){
  const a=Math.floor(rand()*10);
  let b;
  if(rand()<0.2)b=a;
  else {const q=Math.floor(rand()*9);b=q>=a?q+1:q;}
  const x=[a,b,Math.floor(rand()*10),Math.floor(rand()*10),Math.floor(rand()*10)].join("");
  signal.update(x);
}
const sf=signal.forecast().probabilities;
let diagonalMass=0;
for(let state=0;state<PURE_INTERACTION_STATES;state++){
  const s=String(state).padStart(5,"0");
  if(s[0]===s[1])diagonalMass+=sf[state];
}
assert.ok(diagonalMass>0.15,"model must recover the synthetic 20% pair interaction; got "+diagonalMass);

console.log("PASS: pure-interaction zero-sum constraints, deterministic full-joint normalization, finite scoring, synthetic pair-signal recovery");
