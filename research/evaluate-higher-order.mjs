#!/usr/bin/env node
/**
 * Unified prequential evaluation for exact 2nd- through 5th-order joint models.
 * Every model forecasts the same draw using only the preceding history.
 * Node 22, no dependencies.
 */
import fs from "node:fs";
import crypto from "node:crypto";
import {referenceFitIPF} from "./independent-reference.mjs";

const STATES=100000, PRIOR_PER_CELL=30, BOOTSTRAPS=2000, SEED=20261130, BLOCK=20;
const MODEL_MAX_SWEEPS=35, CONVERGENCE_TOL=1e-7;
const WINDOW=200, MIN_HISTORY=100;

function assert(ok,msg){if(!ok)throw new Error(msg);}
function sha256(bytes){return crypto.createHash("sha256").update(bytes).digest("hex");}
function parseCSV(s){
  const lines=s.trim().split(/\r?\n/);assert(lines[0]==="period,date,winningNumber","CSV header mismatch");
  const rows=lines.slice(1).map((line,i)=>{
    const p=line.split(",");assert(p.length===3&&/^\d{7}$/.test(p[0])&&/^\d{4}-\d{2}-\d{2}$/.test(p[1])&&/^\d{5}$/.test(p[2]),"bad CSV row "+(i+2));
    const dt=new Date(p[1]+"T00:00:00Z");assert(!Number.isNaN(+dt)&&dt.toISOString().slice(0,10)===p[1],"bad date "+p[0]);
    return {period:p[0],date:p[1],digits:p[2].split("").map(Number),number:p[2]};
  });
  for(let i=1;i<rows.length;i++){
    const a=rows[i-1],b=rows[i],ay=+a.period.slice(0,4),an=+a.period.slice(4),by=+b.period.slice(0,4),bn=+b.period.slice(4);
    assert((by===ay&&bn===an+1)||(by===ay+1&&bn===1),"period discontinuity "+a.period+" -> "+b.period);
    assert(b.date>a.date,"date order failure "+b.period);
  }
  return rows;
}
function combinations(k){
  const out=[];
  function rec(prefix,next){
    if(prefix.length===k){out.push(prefix);return;}
    for(let x=next;x<=5-(k-prefix.length);x++)rec([...prefix,x],x+1);
  }
  rec([],0);return out;
}
const DIGITS=Array.from({length:5},(_,i)=>Uint8Array.from({length:STATES},(_,s)=>Math.floor(s/10**(4-i))%10));
const FAMILIES={};
for(let order=2;order<=5;order++){
  FAMILIES[order]=combinations(order).map(positions=>{
    const cells=Uint32Array.from({length:STATES},(_,s)=>{
      let c=0;for(const pos of positions)c=c*10+DIGITS[pos][s];return c;
    });
    return {positions,cells,size:10**order};
  });
}
function buildTargets(rows,end,order){
  return FAMILIES[order].map(({positions,size})=>{
    const counts=new Float64Array(size);
    for(let t=0;t<end;t++){
      let cell=0;for(const pos of positions)cell=cell*10+rows[t].digits[pos];counts[cell]++;
    }
    const alpha=PRIOR_PER_CELL*size;
    const target=new Float64Array(size),den=end+alpha,prior=PRIOR_PER_CELL;
    for(let c=0;c<size;c++)target[c]=(counts[c]+prior)/den;
    // Re-normalize the finite-precision Dirichlet vector, especially at order five (100,000 cells).
    normalize(target);
    return target;
  });
}
function normalize(p){
  let sum=0,comp=0;
  for(const x of p){const y=x-comp,t=sum+y;comp=(t-sum)-y;sum=t;}
  assert(Number.isFinite(sum)&&sum>0,"invalid joint mass");
  for(let i=0;i<p.length;i++){
    p[i]/=sum;
    assert(Number.isFinite(p[i])&&p[i]>=0,"invalid normalized joint probability");
  }
}
function fitOrder(rows,end,order,initialP=null){
  const specs=FAMILIES[order],targets=buildTargets(rows,end,order);
  for(let k=0;k<targets.length;k++){
    let total=0,comp=0;
    for(const x of targets[k]){
      assert(Number.isFinite(x)&&x>0,"invalid target marginal for order "+order);
      const y=x-comp,t=total+y;comp=(t-total)-y;total=t;
    }
    assert(Math.abs(total-1)<=1e-12,"target marginal is not normalized for order "+order);
  }
  if(order===5)return {p:targets[0],maxMarginalError:0,iterations:0,converged:true};
  const p=initialP?new Float64Array(initialP):new Float64Array(STATES);if(!initialP)p.fill(1/STATES);
  const maxSweeps=MODEL_MAX_SWEEPS;
  let maxError=Infinity,iterations=0;
  for(let it=0;it<maxSweeps;it++){
    iterations=it+1;
    for(let k=0;k<specs.length;k++){
      const {cells,size}=specs[k],target=targets[k],cur=new Float64Array(size);
      for(let s=0;s<STATES;s++)cur[cells[s]]+=p[s];
      const ratio=new Float64Array(size);
      for(let c=0;c<size;c++){assert(cur[c]>0&&Number.isFinite(cur[c]),"invalid current marginal");ratio[c]=target[c]/cur[c];}
      for(let s=0;s<STATES;s++)p[s]*=ratio[cells[s]];
      // Match the locked IPF protocol: normalize after every constraint update.
      normalize(p);
    }
    maxError=0;
    for(let k=0;k<specs.length;k++){
      const {cells,size}=specs[k],target=targets[k],got=new Float64Array(size);
      for(let s=0;s<STATES;s++)got[cells[s]]+=p[s];
      for(let c=0;c<size;c++)maxError=Math.max(maxError,Math.abs(got[c]-target[c]));
    }
    // Locked protocol: execute all 35 sweeps; convergence is diagnostic only.
  }
  const converged=maxError<=CONVERGENCE_TOL;
  assert(Number.isFinite(maxError)&&maxError>=0,"invalid IPF convergence diagnostic");
  return {p,maxMarginalError:maxError,iterations,converged};
}
const EXPERT_PRIOR={order2:0.0125,order3:0.0125,order4:0.0125,order5:0.0125,uniform:0.95};
function weightsAt(losses,t){
  const names=Object.keys(losses);
  // Fixed-share epochs use a conservative prior anchored on the uniform expert.
  // The prior is fixed before evaluation; only strictly prior log-losses update it.
  const start=Math.floor(t/WINDOW)*WINDOW;
  const logWeights=names.map(name=>{
    let cumulative=0;
    for(let i=start;i<t;i++)cumulative+=losses[name][i];
    const prior=EXPERT_PRIOR[name]??(1/names.length);
    return Math.log(prior)-cumulative;
  });
  const maxLog=Math.max(...logWeights);
  const raw=logWeights.map(x=>Math.exp(x-maxLog));
  const total=raw.reduce((a,b)=>a+b,0);
  return Object.fromEntries(names.map((name,i)=>[name,raw[i]/total]));
}
function blend(models,w){
  const p=new Float64Array(STATES);
  for(const name of Object.keys(models)){
    const q=models[name],a=w[name];
    for(let s=0;s<STATES;s++)p[s]+=a*q[s];
  }
  normalize(p);return p;
}
function jointScore(p,index){
  const actual=Math.max(p[index],Number.MIN_VALUE);
  let squares=0;for(const x of p)squares+=x*x;
  return {logLoss:-Math.log(actual),brier:1-2*actual+squares};
}
function bestSingle(losses,t){
  const names=Object.keys(losses);let best=names[0],bestMean=Infinity;
  const start=Math.max(0,t-WINDOW);
  if(t-start<MIN_HISTORY)return best;
  for(const name of names){
    let sum=0;for(let i=start;i<t;i++)sum+=losses[name][i];
    const mean=sum/(t-start);if(mean<bestMean){bestMean=mean;best=name;}
  }
  return best;
}
function rng32(seed){return()=>{let t=seed+=0x6D2B79F5;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296;};}
function quantile(a,q){const x=[...a].sort((u,v)=>u-v);return x[Math.floor(q*(x.length-1))];}
function bootstrap(diff,seed){
  const n=diff.length,rng=rng32(seed),samples=new Float64Array(BOOTSTRAPS),nullSamples=new Float64Array(BOOTSTRAPS);
  let obs=0;for(const x of diff){assert(Number.isFinite(x),"non-finite bootstrap input");obs+=x;}obs/=n;
  const centered=Array.from(diff,x=>x-obs);
  for(let b=0;b<BOOTSTRAPS;b++){
    let sum=0,nullSum=0,k=0;
    while(k<n){
      const start=Math.floor(rng()*n),len=Math.min(BLOCK,n-k);
      for(let j=0;j<len;j++){const idx=(start+j)%n;sum+=diff[idx];nullSum+=centered[idx];}
      k+=len;
    }
    samples[b]=sum/n;nullSamples[b]=nullSum/n;
  }
  let extreme=0;for(const x of nullSamples)if(Math.abs(x)>=Math.abs(obs))extreme++;
  return {mean:obs,ci95:[quantile(Array.from(samples),.025),quantile(Array.from(samples),.975)],p:(extreme+1)/(BOOTSTRAPS+1),pValueMethod:"two-sided centered circular moving-block bootstrap under zero-mean null"};
}
function holm(tests){
  const sorted=tests.map((x,i)=>({...x,index:i})).sort((a,b)=>a.p-b.p);let prev=0;
  for(let i=0;i<sorted.length;i++){prev=Math.max(prev,Math.min(1,(sorted.length-i)*sorted[i].p));sorted[i].holm_p=prev;}
  return sorted.sort((a,b)=>a.index-b.index).map(({index,...x})=>x);
}
function topLabelCalibration(confidence,correct,bins=10){
  assert(confidence.length===correct.length&&confidence.length>0,"invalid top-label calibration sample");
  const rows=confidence.map((c,i)=>{assert(Number.isFinite(c)&&c>=0&&c<=1,"invalid top-label confidence");return {c,y:correct[i]?1:0,i};}).sort((a,b)=>a.c-b.c||a.i-b.i);
  const result=[];let ece=0;
  for(let b=0;b<bins;b++){
    const lo=Math.floor(b*rows.length/bins),hi=Math.floor((b+1)*rows.length/bins);
    if(hi<=lo)continue;let confidenceSum=0,accuracySum=0;
    for(let i=lo;i<hi;i++){confidenceSum+=rows[i].c;accuracySum+=rows[i].y;}
    const n=hi-lo,meanConfidence=confidenceSum/n,accuracy=accuracySum/n;
    ece+=n/rows.length*Math.abs(meanConfidence-accuracy);
    result.push({n,meanConfidence,accuracy,absoluteGap:Math.abs(meanConfidence-accuracy)});
  }
  return {ece,bins:result,observations:rows.length};
}
function evaluateBlock(rows,start,end,blockNo){
  const names=["order2","order3","order4","order5"],expertNames=[...names,"uniform"],logs=Object.fromEntries(expertNames.map(n=>[n,[]]));
  const topConfidence=Object.fromEntries([...expertNames,"dynamic"].map(n=>[n,[]]));
  const topCorrect=Object.fromEntries([...expertNames,"dynamic"].map(n=>[n,[]]));
  const diffs=Object.fromEntries([...names,"dynamic"].map(n=>[n,{log:[],brier:[]}]));
  const ensembleVsBest={log:[],brier:[]},dynamicLosses=[],maxErrors=Object.fromEntries(names.map(n=>[n,0]));
  let exact=Object.fromEntries([...names,"dynamic"].map(n=>[n,0]));
  const previousFits={};
  for(let t=start;t<end;t++){
    const models={};
    for(let order=2;order<=5;order++){
      const fit=fitOrder(rows,t,order,previousFits[order]||null),name="order"+order;
      assert(fit.converged,"IPF failed to converge at "+rows[t].period+" for "+name+"; error="+fit.maxMarginalError);
      models[name]=fit.p;previousFits[order]=fit.p;
      maxErrors[name]=Math.max(maxErrors[name],fit.maxMarginalError);
    }
    const localIndex=t-start;
    const uniformLog=Math.log(STATES),uniformBrier=1-1/STATES;
    models.uniform=new Float64Array(STATES);models.uniform.fill(1/STATES);
    const bestPrior=bestSingle(logs,localIndex);
    const w=weightsAt(logs,localIndex),mix=blend(models,w),actual=Number(rows[t].number);
    const scores={uniform:{logLoss:uniformLog,brier:uniformBrier}};
    for(const name of names){
      scores[name]=jointScore(models[name],actual);
      diffs[name].log.push(uniformLog-scores[name].logLoss);
      diffs[name].brier.push(uniformBrier-scores[name].brier);
      logs[name].push(scores[name].logLoss);
      let top=0;for(let s=1;s<STATES;s++)if(models[name][s]>models[name][top])top=s;
      const topHit=top===actual;topConfidence[name].push(models[name][top]);topCorrect[name].push(topHit);
      if(topHit)exact[name]++;
    }
    logs.uniform.push(uniformLog);
    // Uniform assigns equal mass to every label; deterministic tie-break selects 00000.
    topConfidence.uniform.push(1/STATES);topCorrect.uniform.push(actual===0);
    const dyn=jointScore(mix,actual);dynamicLosses.push(dyn.logLoss);diffs.dynamic.log.push(uniformLog-dyn.logLoss);diffs.dynamic.brier.push(uniformBrier-dyn.brier);
    let dynTop=0;for(let s=1;s<STATES;s++)if(mix[s]>mix[dynTop])dynTop=s;
    const dynHit=dynTop===actual;topConfidence.dynamic.push(mix[dynTop]);topCorrect.dynamic.push(dynHit);if(dynHit)exact.dynamic++;
    const bestScore=scores[bestPrior];
    ensembleVsBest.log.push(bestScore.logLoss-dyn.logLoss);
    ensembleVsBest.brier.push(bestScore.brier-dyn.brier);
  }
  const tests=[];
  for(const name of [...names,"dynamic"]){
    for(const metric of ["log","brier"]){
      const r=bootstrap(diffs[name][metric],SEED+blockNo*100+tests.length);
      tests.push({name:"block"+blockNo+"_"+name+"_"+metric+"_vs_uniform",...r,ciLowerAboveZero:r.ci95[0]>0});
    }
  }
  for(const metric of ["log","brier"]){
    const r=bootstrap(ensembleVsBest[metric],SEED+blockNo*100+tests.length);
    tests.push({name:"block"+blockNo+"_dynamic_"+metric+"_vs_prequential_best_single",...r,ciLowerAboveZero:r.ci95[0]>0});
  }
  const epochRegrets=[];
  for(let from=0;from<dynamicLosses.length;from+=WINDOW){
    const to=Math.min(dynamicLosses.length,from+WINDOW);
    let mixLoss=0;for(let i=from;i<to;i++)mixLoss+=dynamicLosses[i];
    const componentLosses=expertNames.map(name=>{let sum=0;for(let i=from;i<to;i++)sum+=logs[name][i];return {name,loss:sum};});
    const best=componentLosses.reduce((a,b)=>b.loss<a.loss?b:a);
    epochRegrets.push({from,to,bestFixedExpert:best.name,mixtureMinusBestFixed:mixLoss-best.loss,bound:-Math.log(EXPERT_PRIOR[best.name])});
  }
  const maxEpochRegret=Math.max(...epochRegrets.map(x=>x.mixtureMinusBestFixed));
  const calibration=Object.fromEntries([...expertNames,"dynamic"].map(name=>[name,topLabelCalibration(topConfidence[name],topCorrect[name])]));
  return {startPeriod:rows[start].period,endPeriod:rows[end-1].period,n:end-start,exactFiveDigitHits:exact,maxMarginalError:maxErrors,topLabelCalibration:calibration,tests,means:Object.fromEntries([...names,"dynamic"].map(name=>[name,{logLossImprovement:diffs[name].log.reduce((a,b)=>a+b,0)/(end-start),brierImprovement:diffs[name].brier.reduce((a,b)=>a+b,0)/(end-start)}])),dynamicVsBestSingle:{logLossImprovement:ensembleVsBest.log.reduce((a,b)=>a+b,0)/(end-start),brierImprovement:ensembleVsBest.brier.reduce((a,b)=>a+b,0)/(end-start)},fixedShareRegret:{epochs:epochRegrets,maxEpochRegret,logKBound:Math.log(expertNames.length),satisfied:epochRegrets.every(x=>x.mixtureMinusBestFixed<=x.bound+1e-9)},rawDifferences:diffs,rawDynamicVsBestSingle:ensembleVsBest};
}
function selfTest(){
  assert(combinations(2).length===10&&combinations(3).length===10&&combinations(4).length===5&&combinations(5).length===1,"interaction family cardinality mismatch");
  const fake={order2:[.2,.3],order3:[.4,.2],order4:[.1,.1],order5:[.5,.3],uniform:[Math.log(STATES),Math.log(STATES)]};
  const initial=weightsAt(fake,0);assert(Math.abs(initial.uniform-.95)<1e-12,"uniform anchor prior mismatch");
  const a=weightsAt(fake,2);fake.order2.push(999);fake.order3.push(0);fake.order4.push(999);fake.order5.push(0);fake.uniform.push(0);
  const b=weightsAt(fake,2);assert(JSON.stringify(a)===JSON.stringify(b),"future losses leaked into ensemble weights");
  const sum=Object.values(a).reduce((x,y)=>x+y,0);assert(Math.abs(sum-1)<1e-12,"weights do not sum to one");
  const datasets=[];
  datasets.push(Array.from({length:300},(_,i)=>({digits:[Math.floor(i/100)%10,Math.floor(i/10)%10,i%10,(i*7)%10,(i*3)%10]})));
  let seed=0x51A7C0DE;
  const next=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>24;};
  datasets.push(Array.from({length:240},()=>({digits:Array.from({length:5},()=>next()%10)})));
  for(let datasetIndex=0;datasetIndex<datasets.length;datasetIndex++){
    const rows=datasets[datasetIndex];
    for(let order=2;order<=5;order++){
      const fit=fitOrder(rows,rows.length,order);
      let mass=0;for(const x of fit.p){assert(Number.isFinite(x)&&x>=0,"invalid fitted probability");mass+=x;}
      assert(Math.abs(mass-1)<1e-10,"fitted joint does not normalize for order "+order);
      assert(fit.converged&&fit.iterations<=MODEL_MAX_SWEEPS,"IPF convergence contract failed for order "+order);
      assert(order===5?fit.iterations===0:fit.iterations===MODEL_MAX_SWEEPS,"locked IPF sweep count mismatch for order "+order);
      const targets=buildTargets(rows,rows.length,order);
      const constraints=FAMILIES[order].map((spec,i)=>({positions:spec.positions,target:targets[i]}));
      const independent=order===5?Array.from(targets[0]):referenceFitIPF(constraints,{iterations:fit.iterations});
      let maxDifference=0;for(let state=0;state<STATES;state++)maxDifference=Math.max(maxDifference,Math.abs(fit.p[state]-independent[state]));
      assert(maxDifference<5e-11,"independent dataset-"+datasetIndex+" order-"+order+" fit mismatch: "+maxDifference);
    }
  }
  const calibrationCheck=topLabelCalibration([.1,.2,.3,.4,.5,.6,.7,.8,.9,1],[false,false,false,false,false,true,true,true,true,true],5);
  assert(calibrationCheck.observations===10&&calibrationCheck.bins.reduce((n,b)=>n+b.n,0)===10,"top-label calibration dropped observations");
  assert(calibrationCheck.ece>=0&&calibrationCheck.ece<=1,"top-label ECE outside [0,1]");
  console.log("PASS: interaction families, causal weights, normalization, independent order-2-to-5 reproduction and top-label calibration diagnostics");
}
export { fitOrder, parseCSV };
const isMain=process.argv[1]&&import.meta.url===new URL("file://"+process.argv[1]).href;
if(isMain&&process.argv[2]==="--self-test"){selfTest();}
else if(isMain){
const file=process.argv[2]||"pl5_5digit.csv",dataBytes=fs.readFileSync(file),rows=parseCSV(dataBytes.toString("utf8"));
assert(rows.length>=2200,"need at least 200 warm-up draws plus two 1,000-draw blocks");
const first=rows.length-2000,mid=first+1000,last=rows.length;
const a=evaluateBlock(rows,first,mid,1),b=evaluateBlock(rows,mid,last,2);
const all=holm([...a.tests,...b.tests]);
const blocks=[a,b];
for(let i=0;i<blocks.length;i++)blocks[i].tests=all.filter(x=>x.name.startsWith("block"+(i+1)+"_"));
const testsPass=all.length===24&&all.every(x=>x.holm_p<.05&&x.ciLowerAboveZero);
const dynamicBeatsBest=blocks.every(x=>x.tests.filter(t=>t.name.includes("vs_prequential_best_single")).every(t=>t.holm_p<.05&&t.ciLowerAboveZero));
const report={
 protocol:"pl5-unified-order2-5-prequential-v1",
 provenance:{hashAlgorithm:"SHA-256",dataFile:file,dataSha256:sha256(dataBytes),evaluatorSha256:sha256(fs.readFileSync(new URL(import.meta.url))),independentReferenceSha256:sha256(fs.readFileSync(new URL("./independent-reference.mjs",import.meta.url))),nodeVersion:process.version,forecastPeriods:{block1:[rows[first].period,rows[mid-1].period],block2:[rows[mid].period,rows[last-1].period]},freezeRule:"deterministic source/data hashes identify the exact retrospective evaluation inputs; this is not a substitute for a prospectively timestamped forecast ledger"},
 data:{rows:rows.length,firstPeriod:rows[0].period,lastPeriod:rows.at(-1).period},
 models:{
  order2:{constraints:10,iterations:`exactly ${MODEL_MAX_SWEEPS}; convergence checked after final sweep (tolerance ${CONVERGENCE_TOL})`,priorPerCell:PRIOR_PER_CELL,alpha:PRIOR_PER_CELL*100},
  order3:{constraints:10,iterations:`exactly ${MODEL_MAX_SWEEPS}; convergence checked after final sweep (tolerance ${CONVERGENCE_TOL})`,priorPerCell:PRIOR_PER_CELL,alpha:PRIOR_PER_CELL*1000},
  order4:{constraints:5,iterations:`exactly ${MODEL_MAX_SWEEPS}; convergence checked after final sweep (tolerance ${CONVERGENCE_TOL})`,priorPerCell:PRIOR_PER_CELL,alpha:PRIOR_PER_CELL*10000},
  order5:{constraints:1,iterations:0,priorPerCell:PRIOR_PER_CELL,alpha:PRIOR_PER_CELL*100000,note:"direct smoothed five-way joint target; equivalent to one full-order constraint"}
 },
 ensemble:{method:"fixed-share Bayesian/exponential-weights mixture on joint log-loss",window:WINDOW,prior:EXPERT_PRIOR,components:["order2","order3","order4","order5","uniform"],cutoff:"strictly before current forecast; current outcome appended only after scoring",guarantee:"within each epoch cumulative mixture log-loss is at most log(5) above the best fixed component, including uniform, in that epoch"},
 evaluation:{method:"same strict expanding-window forecasts for all four models, ensemble and uniform baseline",blocks},
 multipleTesting:{method:"Holm across 24 tests: four orders plus dynamic versus uniform, log-loss and Brier, plus dynamic versus past-selected best single model, log-loss and Brier, in each block",tests:all.length,allTestsPass:testsPass},
 calibration:{method:"top-label reliability: confidence of highest-probability five-digit outcome versus whether that outcome occurred; equal-count deciles; descriptive diagnostic, not a model-selection gate",blocks:blocks.map((b,i)=>({block:i+1,models:b.topLabelCalibration}))},
 gates:{
  bothBlocksEveryModelBeatsUniform:all.filter(x=>x.name.includes("vs_uniform")).length===20&&all.filter(x=>x.name.includes("vs_uniform")).every(x=>x.holm_p<.05&&x.ciLowerAboveZero),
  dynamicBeatsPrequentialBestSingleInBothBlocks:dynamicBeatsBest,
  all24HolmTestsPass:testsPass,
  allModelMarginalsConverged:blocks.every(x=>Object.values(x.maxMarginalError).every(e=>e<=CONVERGENCE_TOL)),
  fixedShareLogLossRegretBound:blocks.every(x=>x.fixedShareRegret.satisfied),
  completeHistoricalCandidateRegistry:false,
  independentFullForecastReproduction:false,
  untouchedProspectiveReplication:false
 },
 decision:{accepted:false,reason:"Independent full reproduction and untouched prospective replication are not yet completed. No model is promoted based on retrospective performance alone."}
};
fs.writeFileSync("research/higher-order-evaluation-report.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify({blocks:blocks.map(x=>({periods:[x.startPeriod,x.endPeriod],means:x.means,dynamicVsBestSingle:x.dynamicVsBestSingle,exactHits:x.exactFiveDigitHits})),tests:all,gates:report.gates,report:"research/higher-order-evaluation-report.json"},null,2));
}
