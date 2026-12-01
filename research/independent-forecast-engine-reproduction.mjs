#!/usr/bin/env node
/**
 * Independent full-state forecast-engine reproduction at the two locked block
 * boundaries. The reference path uses decimal-string state decoding and a
 * separately implemented target counter/IPF routine.
 *
 * Scope is explicit: this verifies all 100,000 probabilities for each order
 * at both block-start training cutoffs; it is not yet a reproduction of all
 * 2,000 rolling forecasts.
 */
import fs from "node:fs";
import crypto from "node:crypto";
import { fitOrder, parseCSV } from "./evaluate-higher-order.mjs";
import { referenceFitIPF } from "./independent-reference.mjs";

const ALPHA_PER_CELL=30, STATES=100000, TOL=5e-11, LOCKED_IPF_SWEEPS=35;
function assert(ok,msg){if(!ok)throw new Error(msg);}
function combinations(k){
  const result=[];
  function visit(prefix,next){
    if(prefix.length===k){result.push(prefix);return;}
    for(let p=next;p<=5-(k-prefix.length);p++)visit([...prefix,p],p+1);
  }
  visit([],0);return result;
}
function independentTargets(rows,end,order){
  const specs=[];
  for(const positions of combinations(order)){
    const size=10**order,counts=new Float64Array(size);
    for(let t=0;t<end;t++){
      let cell=0;
      for(const pos of positions)cell=cell*10+rows[t].digits[pos];
      counts[cell]++;
    }
    const target=new Array(size);
    const denominator=end+ALPHA_PER_CELL*size;
    let total=0;
    for(let cell=0;cell<size;cell++){
      target[cell]=(counts[cell]+ALPHA_PER_CELL)/denominator;
      total+=target[cell];
    }
    for(let cell=0;cell<size;cell++)target[cell]/=total;
    specs.push({positions,target});
  }
  return specs;
}
function compareVectors(actual,reference){
  assert(actual.length===STATES&&reference.length===STATES,"full vector must contain 100,000 states");
  let maxAbs=0,l1=0,sumActual=0,sumReference=0;
  for(let i=0;i<STATES;i++){
    const a=actual[i],b=reference[i];
    assert(Number.isFinite(a)&&a>=0&&Number.isFinite(b)&&b>=0,"invalid probability at state "+i);
    const d=Math.abs(a-b);if(d>maxAbs)maxAbs=d;l1+=d;
    sumActual+=a;sumReference+=b;
  }
  return {maxAbsDifference:maxAbs,l1Difference:l1,productionSum:sumActual,referenceSum:sumReference};
}
const file=process.argv[2]||"pl5_5digit.csv";
const bytes=fs.readFileSync(file),rows=parseCSV(bytes.toString("utf8"));
assert(rows.length>=2200,"insufficient rows for two locked 1,000-draw blocks");
const first=rows.length-2000,mid=first+1000;
const checkpoints=[{block:1,end:first,period:rows[first].period},{block:2,end:mid,period:rows[mid].period}];
const results=[];
for(const checkpoint of checkpoints){
  for(let order=2;order<=5;order++){
    const production=fitOrder(rows,checkpoint.end,order,null);
    assert(production.converged,"production fit did not converge at block "+checkpoint.block+" order "+order);
    const constraints=independentTargets(rows,checkpoint.end,order);
    const reference=referenceFitIPF(constraints,{iterations:LOCKED_IPF_SWEEPS});
    const metrics=compareVectors(production.p,reference);
    assert(metrics.maxAbsDifference<=TOL,
      "full-vector mismatch block "+checkpoint.block+" order "+order+": "+metrics.maxAbsDifference);
    results.push({
      block:checkpoint.block,forecastPeriod:checkpoint.period,trainingRows:checkpoint.end,
      order,iterations:production.iterations,referenceIterations:order===5?0:LOCKED_IPF_SWEEPS,maxMarginalError:production.maxMarginalError,
      ...metrics,passed:true
    });
  }
}
const report={
  protocol:"pl5-independent-full-state-engine-reproduction-v1",
  data:{rows:rows.length,firstPeriod:rows[0].period,lastPeriod:rows.at(-1).period,sha256:crypto.createHash("sha256").update(bytes).digest("hex")},
  method:"independent decimal-string state decoding, separately counted smoothed targets, separate IPF implementation; elementwise comparison over all 100,000 joint states",
  toleranceMaxAbsoluteDifference:TOL,
  checkpoints:checkpoints.map(({block,end,period})=>({block,trainingRows:end,forecastPeriod:period})),
  comparisons:results,
  totalFullVectorComparisons:results.length,
  totalProbabilityCellsCompared:results.length*STATES,
  passed:results.length===8&&results.every(x=>x.passed),
  limitation:"This verifies all 100,000 probabilities for eight boundary forecasts (four orders at the start of each 1,000-draw block). It does not yet independently regenerate all 2,000 rolling forecasts or their dynamic ensemble."
};
fs.writeFileSync("research/independent-forecast-engine-reproduction.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify({passed:report.passed,totalFullVectorComparisons:report.totalFullVectorComparisons,totalProbabilityCellsCompared:report.totalProbabilityCellsCompared,comparisons:results,report:"research/independent-forecast-engine-reproduction.json"},null,2));
