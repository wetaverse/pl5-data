#!/usr/bin/env node
/**
 * PL5 locked IPF evaluation. Node 22, no third-party dependencies.
 * Usage: node research/evaluate-ipf.mjs [csv-path]
 */
import fs from "node:fs";
import crypto from "node:crypto";

const ALPHA = 3000;
const SWEEPS = 35;
const BLOCKS = [1000, 1000];
const BOOTSTRAPS = 2000;
const SEED = 20261130;
const TOL = 1e-10;
const STATES = 100000;
const PAIRS = [];
for (let i=0;i<5;i++) for(let j=i+1;j<5;j++) PAIRS.push([i,j]);
// Precompute state digits and pair-cell indices once. This is an exact lookup
// optimization: it changes no probabilities, update order, or floating-point
// operation order inside any cell accumulation.
const STATE_DIGITS = Array.from({length:5},(_,i)=>Uint8Array.from({length:STATES},(_,s)=>Math.floor(s/10**(4-i))%10));
const STATE_PAIR_CELL = PAIRS.map(([i,j])=>Uint8Array.from({length:STATES},(_,s)=>STATE_DIGITS[i][s]*10+STATE_DIGITS[j][s]));
const MODELS = ["ipf_pairwise_alpha3000_sweeps35"]; // locked registry; append every explored candidate before testing

function assert(ok,msg){ if(!ok) throw new Error(msg); }
function parseCSV(s){
  const lines=s.trim().split(/\r?\n/);
  assert(lines[0]==="period,date,winningNumber","CSV header mismatch");
  const rows=lines.slice(1).map((line,k)=>{
    const p=line.split(",");
    assert(p.length===3 && /^\d{7}$/.test(p[0]) && /^\d{4}-\d{2}-\d{2}$/.test(p[1]) && /^\d{5}$/.test(p[2]),"bad CSV row "+(k+2));
    const [y,n]=[+p[0].slice(0,4),+p[0].slice(4)];
    assert(y>=2004 && n>=1,"invalid period "+p[0]);
    const dt=new Date(p[1]+"T00:00:00Z");
    assert(!Number.isNaN(+dt) && dt.toISOString().slice(0,10)===p[1],"invalid date "+p[0]);
    return {period:p[0],date:p[1],digits:p[2].split("").map(Number),number:p[2]};
  });
  const seen=new Set();
  for(let k=0;k<rows.length;k++){
    const r=rows[k]; assert(!seen.has(r.period),"duplicate period "+r.period); seen.add(r.period);
    if(k){
      const a=rows[k-1], ay=+a.period.slice(0,4), an=+a.period.slice(4), by=+r.period.slice(0,4), bn=+r.period.slice(4);
      assert((by===ay && bn===an+1)||(by===ay+1 && bn===1),"period gap/order: "+a.period+" -> "+r.period);
      assert(r.date>a.date,"date not increasing at "+r.period);
    }
  }
  return rows;
}
function norm(a){let s=0;for(const x of a)s+=x;assert(Number.isFinite(s)&&s>0,"invalid normalization");for(let i=0;i<a.length;i++)a[i]/=s;}
function pairIndex(i,j,a,b){return i*100000+j*10000+a*10+b;}
function marginal2(p,pairNumber){
  const m=new Float64Array(100),cell=STATE_PAIR_CELL[pairNumber];
  for(let s=0;s<STATES;s++)m[cell[s]]+=p[s];
  return m;
}
function trainCounts(rows,end){
  const uni=Array.from({length:5},()=>new Float64Array(10));
  const pair=PAIRS.map(()=>new Float64Array(100));
  for(let t=0;t<end;t++){
    const d=rows[t].digits;
    for(let i=0;i<5;i++)uni[i][d[i]]++;
    for(let k=0;k<PAIRS.length;k++){const [i,j]=PAIRS[k];pair[k][d[i]*10+d[j]]++;}
  }
  return {uni,pair,n:end};
}
function fitIPF(rows,end){
  const {uni,pair,n}=trainCounts(rows,end);
  const target=pair.map(c=>{const q=new Float64Array(100);for(let z=0;z<100;z++)q[z]=(c[z]+ALPHA/100)/(n+ALPHA);return q;});
  const posTarget=uni.map(c=>{const q=new Float64Array(10);for(let d=0;d<10;d++)q[d]=(c[d]+ALPHA/10)/(n+ALPHA);return q;});
  const p=new Float64Array(STATES);p.fill(1/STATES);
  for(let sweep=0;sweep<SWEEPS;sweep++){
    for(let k=0;k<PAIRS.length;k++){
      const cur=marginal2(p,k), q=target[k], ratio=new Float64Array(100),cell=STATE_PAIR_CELL[k];
      for(let z=0;z<100;z++){assert(cur[z]>0,"zero current pair marginal");ratio[z]=q[z]/cur[z];}
      for(let s=0;s<STATES;s++)p[s]*=ratio[cell[s]];
      norm(p);
    }
  }
  // Joint-derived marginals are the sole position forecasts.
  const marg=Array.from({length:5},()=>new Float64Array(10));
  for(let s=0;s<STATES;s++)for(let i=0;i<5;i++)marg[i][STATE_DIGITS[i][s]]+=p[s];
  let maxErr=0;
  for(let i=0;i<5;i++)for(let d=0;d<10;d++)maxErr=Math.max(maxErr,Math.abs(marg[i][d]-posTarget[i][d]));
  let pairErr=0;
  for(let k=0;k<PAIRS.length;k++){const got=marginal2(p,k);for(let z=0;z<100;z++)pairErr=Math.max(pairErr,Math.abs(got[z]-target[k][z]));}
  assert(Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-12,"joint sum != 1");
  // finite-sweep convergence is measured and reported, not hidden
  return {p,marg,maxPositionMarginalError:maxErr,maxPairMarginalError:pairErr};
}
function brier10(q,y){let z=0;for(let d=0;d<10;d++){const e=q[d]-(d===y?1:0);z+=e*e;}return z;}
function calibration(pred,truth,bins=10){
  const arr=pred.map((p,i)=>({c:Math.max(...p),hit:p.indexOf(Math.max(...p))===truth[i]})).sort((a,b)=>a.c-b.c);
  return calibrationConfidence(arr.map(x=>x.c),arr.map(x=>x.hit),bins);
}
function calibrationConfidence(confidence,correct,bins=10){
  const arr=confidence.map((c,i)=>({c,hit:correct[i]})).sort((a,b)=>a.c-b.c);
  let ece=0;const rows=[];
  for(let b=0;b<bins;b++){const lo=Math.floor(b*arr.length/bins),hi=Math.floor((b+1)*arr.length/bins);if(hi===lo)continue;let c=0,h=0;for(let i=lo;i<hi;i++){c+=arr[i].c;h+=arr[i].hit?1:0;}const conf=c/(hi-lo),acc=h/(hi-lo);ece+=(hi-lo)/arr.length*Math.abs(conf-acc);rows.push({n:hi-lo,confidence:conf,accuracy:acc});}
  return {ece,bins:rows};
}
function mulberry32(a){return function(){let t=a+=0x6D2B79F5;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296;};}
function quantile(a,q){const x=[...a].sort((u,v)=>u-v);return x[Math.floor(q*(x.length-1))];}
function bootstrap(diff,blockLen=20){
  const n=diff.length,rng=mulberry32(SEED),means=new Float64Array(BOOTSTRAPS);
  for(let b=0;b<BOOTSTRAPS;b++){let sum=0,k=0;while(k<n){const start=Math.floor(rng()*n),len=Math.min(blockLen,n-k);for(let j=0;j<len;j++)sum+=diff[(start+j)%n];k+=len;}means[b]=sum/n;}
  const vals=Array.from(means),obs=diff.reduce((a,b)=>a+b,0)/n;
  // centered two-sided bootstrap p-value; add-one correction.
  let extreme=0;for(const v of vals)if(Math.abs(v-obs)>=Math.abs(obs))extreme++;
  return {mean:obs,ci95:[quantile(vals,.025),quantile(vals,.975)],p:(extreme+1)/(BOOTSTRAPS+1),blockLength:20,resamples:BOOTSTRAPS};
}
function holm(items){
  const sorted=items.map((x,i)=>({...x,idx:i})).sort((a,b)=>a.p-b.p),m=items.length;let prev=0;
  for(let r=0;r<m;r++){const adj=Math.max(prev,Math.min(1,(m-r)*sorted[r].p));sorted[r].holm_p=adj;prev=adj;}
  return sorted.sort((a,b)=>a.idx-b.idx).map(({idx,...x})=>x);
}
function score(rows,start,end){
  const n=end-start, posDiff=Array.from({length:5},()=>[]), posBrier=Array.from({length:5},()=>[]), posHits=Array.from({length:5},()=>0), jointDiff=[],jointBrier=[],posPred=Array.from({length:5},()=>[]),posTruth=Array.from({length:5},()=>[]),jointPred=[],jointTruth=[];
  let exactHits=0, maxMargErr=0,maxPairErr=0;
  const jointTopConfidence=[],jointTopCorrect=[];
  for(let t=start;t<end;t++){
    const f=fitIPF(rows,t),d=rows[t].digits,idx=+rows[t].number;
    const pp=f.p[idx], jl=-Math.log(Math.max(pp,Number.MIN_VALUE)),jb=1-2*pp+f.p.reduce((s,x)=>s+x*x,0);
    jointDiff.push(Math.log(STATES)-jl);jointBrier.push(1-1/STATES-jb);
    // Joint calibration is based on the maximum probability among all 100,000 outcomes.
    let bestIndex=0,bestProb=-1;
    for(let s=0;s<STATES;s++)if(f.p[s]>bestProb){bestProb=f.p[s];bestIndex=s;}
    if(bestIndex===idx)exactHits++;
    jointTopConfidence.push(bestProb);jointTopCorrect.push(bestIndex===idx);
    maxMargErr=Math.max(maxMargErr,f.maxPositionMarginalError);maxPairErr=Math.max(maxPairErr,f.maxPairMarginalError);
    for(let i=0;i<5;i++){
      const q=f.marg[i],loss=-Math.log(Math.max(q[d[i]],Number.MIN_VALUE)),br=brier10(q,d[i]);
      posDiff[i].push(Math.log(10)-loss);posBrier[i].push(.9-br);if(q.indexOf(Math.max(...q))===d[i])posHits[i]++;posPred[i].push(Array.from(q));posTruth[i].push(d[i]);
    }
  }
  const tests=[];
  for(let i=0;i<5;i++)tests.push({name:"position_"+(i+1)+"_logloss_improvement",...bootstrap(posDiff[i])});
  for(let i=0;i<5;i++)tests.push({name:"position_"+(i+1)+"_brier_improvement",...bootstrap(posBrier[i])});
  tests.push({name:"joint_logloss_improvement",...bootstrap(jointDiff)});
  tests.push({name:"joint_brier_improvement",...bootstrap(jointBrier)});
  const corrected=holm(tests);
  const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
  return {
    n,startPeriod:rows[start].period,endPeriod:rows[end-1].period,
    exactFiveDigitHits:exactHits,
    position:posDiff.map((a,i)=>({position:i+1,meanLogLossImprovement:mean(a),logLossImprovementCI95:bootstrap(a).ci95,meanBrierImprovement:mean(posBrier[i]),brierImprovementCI95:bootstrap(posBrier[i]).ci95,topDigitHitRate:posHits[i]/n,topLabelCalibration:calibration(posPred[i],posTruth[i]).ece})),
    joint:{meanLogLossImprovement:mean(jointDiff),logLossImprovementCI95:bootstrap(jointDiff).ci95,meanBrierImprovement:mean(jointBrier),brierImprovementCI95:bootstrap(jointBrier).ci95,topLabelCalibration:calibrationConfidence(jointTopConfidence,jointTopCorrect).ece},
    holmCorrectedPrimaryTests:corrected,
    consistency:{maxPositionMarginalError:maxMargErr,maxPairMarginalError:maxPairErr},
    rawForReproduction:{positionLogLossDifferences:posDiff,positionBrierDifferences:posBrier,jointLogLossDifferences:jointDiff,jointBrierDifferences:jointBrier}
  };
}
function selfTest(){
  for(let s=0;s<STATES;s++){
    for(let i=0;i<5;i++)assert(STATE_DIGITS[i][s]===Math.floor(s/10**(4-i))%10,"state digit lookup mismatch");
    for(let k=0;k<PAIRS.length;k++){
      const [i,j]=PAIRS[k],expected=STATE_DIGITS[i][s]*10+STATE_DIGITS[j][s];
      assert(STATE_PAIR_CELL[k][s]===expected,"pair-cell lookup mismatch");
    }
  }
  const p=Float64Array.from({length:STATES},(_,s)=>(s%97+1)/((STATES-1)%97+1));
  for(let k=0;k<PAIRS.length;k++){
    const [i,j]=PAIRS[k],old=new Float64Array(100),fast=marginal2(p,k);
    for(let state=0;state<STATES;state++){
      const a=Math.floor(state/10**(4-i))%10,b=Math.floor(state/10**(4-j))%10;
      old[a*10+b]+=p[state];
    }
    for(let z=0;z<100;z++)assert(Object.is(old[z],fast[z]),"marginal accumulation changed");
    const ratio=Float64Array.from({length:100},(_,z)=>(z+1)/100),oldP=new Float64Array(p),fastP=new Float64Array(p),cell=STATE_PAIR_CELL[k];
    for(let state=0;state<STATES;state++){
      const a=Math.floor(state/10**(4-i))%10,b=Math.floor(state/10**(4-j))%10;
      oldP[state]*=ratio[a*10+b];
    }
    for(let state=0;state<STATES;state++)fastP[state]*=ratio[cell[state]];
    for(let state=0;state<STATES;state++)assert(Object.is(oldP[state],fastP[state]),"IPF update changed");
  }
  console.log("PASS: precomputed state/pair indices are bitwise-equivalent to direct indexing");
}
if(process.argv[2]==="--self-test"){selfTest();process.exit(0);}
const file=process.argv[2]||"pl5_5digit.csv";
const inputBytes=fs.readFileSync(file);
const rows=parseCSV(inputBytes.toString("utf8"));
assert(rows.length>=BLOCKS.reduce((a,b)=>a+b,0)+100,"not enough history for 2x1000 test plus warmup");
const first=rows.length-2000,mid=first+1000,last=rows.length;
const a=score(rows,first,mid),b=score(rows,mid,last);
const allTests=holm([
  ...a.holmCorrectedPrimaryTests.map(x=>({...x,name:"block1_"+x.name})),
  ...b.holmCorrectedPrimaryTests.map(x=>({...x,name:"block2_"+x.name}))
]);
a.holmCorrectedPrimaryTests=allTests.filter(x=>x.name.startsWith("block1_"));
b.holmCorrectedPrimaryTests=allTests.filter(x=>x.name.startsWith("block2_"));
const gates={
  bothBlocksAllTwelveHolmPBelow005:allTests.length===24 && allTests.every(x=>x.holm_p<0.05),
  bothBlocksAllTwelveImprovementCILowerAboveZero:allTests.length===24 && allTests.every(x=>x.ci95[0]>0),
  completeHistoricalCandidateRegistry:false,
  bothBlocksPositionAndPairMarginalErrorsWithinTolerance:[a,b].every(x=>x.consistency.maxPositionMarginalError<=TOL && x.consistency.maxPairMarginalError<=TOL),
  dataHasTwoCompleteDisjointBlocks:rows.length>=2000
};
const report={
 protocol:"pl5-ipf-joint-v1",dataFile:file,data:{sha256:crypto.createHash("sha256").update(inputBytes).digest("hex"),rows:rows.length,firstPeriod:rows[0].period,lastPeriod:rows.at(-1).period},rows:rows.length,firstPeriod:rows[0].period,lastPeriod:rows.at(-1).period,
 formula:{alpha:ALPHA,iterations:SWEEPS,prior:"uniform joint",pairTarget:"(count + alpha/100)/(N+alpha)",positionTarget:"joint marginal only",pairOrder:PAIRS},
 evaluation:{method:"strict expanding-window prequential; each forecast uses draws strictly before target draw",blocks:[a,b]},
 modelRegistry:MODELS,multipleTesting:"Holm across all 24 primary tests (12 endpoints per block: five positional Log-loss, five positional Brier, joint Log-loss, joint Brier). Only one v1 candidate is registered, but the complete historical universe of previously explored models is not recoverable; global model-search correction is therefore incomplete and blocks acceptance.",
 bootstrap:{method:"circular moving-block bootstrap",blockLength:20,resamples:BOOTSTRAPS,seed:SEED,confidenceLevel:.95},
 decision:{
   accepted:Object.values(gates).every(Boolean) && false,
   gates,
   reason:"Historical candidate-model search registry is incomplete, so its full data-snooping penalty cannot be calculated. In addition, these archived periods are retrospective; an untouched prospective 2,000-draw replication and independent reproduction are required.",
   note:"A score improvement is evidence only; fair independent lottery draws remain non-predictable."
 }
};
fs.writeFileSync("research/ipf-evaluation-report.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify({periods:[a.startPeriod,a.endPeriod,b.startPeriod,b.endPeriod],block1:a.holmCorrectedPrimaryTests,block2:b.holmCorrectedPrimaryTests,consistency:[a.consistency,b.consistency],gates,report:"research/ipf-evaluation-report.json"},null,2));
