#!/usr/bin/env node
import fs from "node:fs";
import crypto from "node:crypto";
import {PureInteractionLogLinear} from "./pure-interaction-loglinear.mjs";
import {UNIFORM_P,brierImprovement,mixtureBrierImprovement} from "./pure-interaction-scoring.mjs";
function assert(x,m){if(!x)throw new Error(m);}
function parse(s){
 const lines=s.trim().split(/\r?\n/);assert(lines[0]==="period,date,winningNumber","CSV header mismatch");
 const rows=lines.slice(1).map((l,i)=>{const p=l.split(",");assert(p.length===3&&/^\d{7}$/.test(p[0])&&/^\d{4}-\d{2}-\d{2}$/.test(p[1])&&/^\d{5}$/.test(p[2]),"bad row "+(i+2));return {period:p[0],date:p[1],number:p[2]};});
 for(let i=1;i<rows.length;i++)assert(rows[i].period>rows[i-1].period&&rows[i].date>rows[i-1].date,"chronology error");
 return rows;
}
function sha(b){return crypto.createHash("sha256").update(b).digest("hex");}
function mean(a){return a.reduce((x,y)=>x+y,0)/a.length;}
const file=process.argv[2]||"pl5_5digit.csv",bytes=fs.readFileSync(file),rows=parse(bytes.toString("utf8"));
assert(rows.length>=2200,"need warmup plus two 1,000-draw blocks");
const warmup=rows.length-2000,model=new PureInteractionLogLinear();
for(let i=0;i<warmup;i++)model.update(rows[i].number);
// Sequential Bayesian guard: posterior odds for interaction expert vs uniform.
// The mixture is a proper predictive distribution and has cumulative log-loss
// regret <= log(1/priorWeight) relative to the uniform expert.
const priorWeight=0.01,logPriorOdds=Math.log(priorWeight/(1-priorWeight));
let logOdds=logPriorOdds;
const blocks=[];
for(let b=0;b<2;b++){
 const start=warmup+b*1000,end=start+1000,raw=[],guarded=[],rawBrier=[],guardedBrier=[],weights=[],rawPositive=[];
 for(let t=start;t<end;t++){
  const actual=Number(rows[t].number),f=model.forecast(),pm=f.probabilities[actual],pu=UNIFORM_P;
  const w=1/(1+Math.exp(-Math.max(-700,Math.min(700,logOdds))));
  const pMix=(1-w)*pu+w*pm;
  raw.push(Math.log(pm/pu));guarded.push(Math.log(pMix/pu));weights.push(w);rawPositive.push(pm>pu);
  rawBrier.push(brierImprovement(pm,f.squares));
  // Shared tested primitive computes baseline-minus-model Brier (positive is better).
  guardedBrier.push(mixtureBrierImprovement(w,pm,f.squares));
  logOdds+=Math.log(pm/pu);
  if(!Number.isFinite(logOdds))logOdds=logOdds>0?700:-700;
  model.update(rows[t].number);
 }
 blocks.push({block:b+1,startPeriod:rows[start].period,endPeriod:rows[end-1].period,n:1000,
  rawPureInteraction:{meanLogLossImprovementOverUniform:mean(raw),meanBrierImprovementOverUniform:mean(rawBrier),positiveDraws:rawPositive.filter(Boolean).length},
  prequentialBayesianGuard:{meanLogLossImprovementOverUniform:mean(guarded),meanBrierImprovementOverUniform:mean(guardedBrier),
    minExpertWeight:Math.min(...weights),maxExpertWeight:Math.max(...weights),finalExpertWeight:1/(1+Math.exp(-Math.max(-700,Math.min(700,logOdds))))}});
}
const report={protocol:"pl5-hierarchical-pure-interaction-loglinear-v2-bayesian-guard",
 provenance:{dataFile:file,dataSha256:sha(bytes),sourceSha256:sha(fs.readFileSync(new URL("./pure-interaction-loglinear.mjs",import.meta.url))),scoringSourceSha256:sha(fs.readFileSync(new URL("./pure-interaction-scoring.mjs",import.meta.url))),independentReferenceSha256:sha(fs.readFileSync(new URL("./pure-interaction-independent.mjs",import.meta.url))),evaluatorSha256:sha(fs.readFileSync(new URL(import.meta.url))),node:process.version},
 data:{rows:rows.length,warmup,firstPeriod:rows[0].period,lastPeriod:rows.at(-1).period},
 model:{type:"hierarchical log-linear pure interactions; subset log-marginal centered along each included axis; orders 1-5; Dirichlet smoothing alpha/cell=30; order shrinkage tau=[100,500,2500,12000,60000]",fullJointStates:100000,
  guard:"prequential Bayesian mixture with uniform expert; initial interaction prior 1%; posterior weight updated only after observing each outcome; cumulative log-loss regret bound log(100)=4.6052 nats against uniform"},
 scoring:{logLossImprovement:"uniform log loss minus model log loss; positive is better",brierImprovement:"uniform multiclass Brier minus model multiclass Brier; positive is better"},
 blocks,decision:{accepted:false,reason:"Retrospective diagnostic only. Raw interaction expert failed both blocks in v1; guarded mixture must still pass the registered multiplicity-adjusted tests, independent full-vector reproduction and prospective confirmation. Bayesian guarding protects cumulative loss against uniform but does not establish a predictive edge."}};
fs.writeFileSync("research/pure-interaction-evaluation.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify({blocks,decision:report.decision,report:"research/pure-interaction-evaluation.json"},null,2));
