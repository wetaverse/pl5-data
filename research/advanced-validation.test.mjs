import test from "node:test";
import assert from "node:assert/strict";
import {normalizeProbability,marginal,referenceMarginal,equalMassCalibration,dynamicWeights,nestedChronologicalFolds,fitHigherOrderIPF,STATES} from "./advanced-validation.mjs";

test("normalization rejects zero, negative, NaN and infinite mass",()=>{
  assert.throws(()=>normalizeProbability(new Float64Array(STATES)));
  const bad=new Float64Array(STATES);bad[0]=-1;assert.throws(()=>normalizeProbability(bad));
  const nan=new Float64Array(STATES);nan[0]=NaN;assert.throws(()=>normalizeProbability(nan));
  const inf=new Float64Array(STATES);inf[0]=Infinity;assert.throws(()=>normalizeProbability(inf));
});

test("normalization remains finite for extreme dynamic range",()=>{
  const p=new Float64Array(STATES);p[0]=Number.MIN_VALUE;p[99999]=1e300;
  const q=normalizeProbability(p);
  assert.ok(Math.abs(q.reduce((a,b)=>a+b,0)-1)<1e-12);
  assert.ok(q.every(Number.isFinite));
});

test("production marginal equals independent string-decoding implementation",()=>{
  const p=new Float64Array(STATES);for(let i=0;i<STATES;i++)p[i]=(i%113)+1;
  const q=normalizeProbability(p);
  for(const positions of [[0],[4],[0,2],[1,3],[0,1,2],[0,1,2,3,4]]){
    const a=marginal(q,positions),b=referenceMarginal(q,positions);
    assert.equal(a.length,b.length);
    for(let i=0;i<a.length;i++)assert.ok(Math.abs(a[i]-b[i])<1e-12);
    assert.ok(Math.abs(a.reduce((x,y)=>x+y,0)-1)<1e-12);
  }
});

test("equal-mass calibration handles tied confidence and reports all observations",()=>{
  const r=equalMassCalibration([.1,.1,.2,.8,.9,.9],[false,true,false,true,true,false],3);
  assert.equal(r.bins.reduce((s,x)=>s+x.n,0),6);
  assert.ok(r.ece>=0&&r.ece<=1);
});

test("dynamic weights remain normalized, floored and equal before minimum history",()=>{
  const short={a:Array(20).fill(.2),b:Array(20).fill(.3)};
  assert.deepEqual(dynamicWeights(short),{a:.5,b:.5});
  const losses={a:Array(200).fill(.2),b:Array(200).fill(.4)};
  const w=dynamicWeights(losses);
  assert.ok(Math.abs(w.a+w.b-1)<1e-12);
  assert.ok(w.a>=.02&&w.b>=.02&&w.a>w.b);
});

test("nested folds are chronological and outer test is untouched",()=>{
  const f=nestedChronologicalFolds(2000,{outerTestSize:200,innerFolds:4,minTrain:600});
  assert.equal(f.outer.testStart,1800);
  assert.equal(f.outer.testEnd,2000);
  for(const x of f.inner){
    assert.equal(x.trainStart,0);
    assert.ok(x.trainEnd<=x.validationStart);
    assert.ok(x.validationStart<x.validationEnd);
    assert.ok(x.validationEnd<=f.outer.testStart);
  }
});

test("higher-order IPF fits a smoothed triple interaction target",()=>{
  const source=new Float64Array(STATES);
  for(let s=0;s<STATES;s++)source[s]=(Math.floor(s/1000)===0?2:1);
  const q=normalizeProbability(source);
  const target=marginal(q,[0,1,2]);
  const fitted=fitHigherOrderIPF([{positions:[0,1,2],target}],{iterations:2});
  assert.ok(fitted.maxMarginalError<1e-12);
  assert.ok(Math.abs(fitted.probability.reduce((a,b)=>a+b,0)-1)<1e-12);
});

test("higher-order IPF rejects zero cells and malformed target distributions",()=>{
  const target=new Float64Array(1000);target.fill(.001);target[0]=0;
  assert.throws(()=>fitHigherOrderIPF([{positions:[0,1,2],target}]));
  const bad=new Float64Array(1000);bad.fill(.001);bad[0]=.002;
  assert.throws(()=>fitHigherOrderIPF([{positions:[0,1,2],target:bad}]));
});
